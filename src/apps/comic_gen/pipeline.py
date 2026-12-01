from typing import Dict, Any, List, Optional, Tuple
import json
import os
import re
import time
import uuid
import subprocess
import threading
import platform
from urllib.parse import quote
from .models import (
    Script,
    GenerationStatus,
    VideoTask,
    Character,
    Scene,
    StoryboardFrame,
    Series,
    PromptConfig,
    ArtDirection,
    GlobalAssetLibrary,
)
from .llm import ScriptProcessor
from .assets import AssetGenerator
from .storyboard import StoryboardGenerator
from .video import VideoGenerator
from .audio import AudioGenerator
from .export import ExportManager
from .task_manager import BackgroundTaskManager, TaskStopped
from ...utils import get_logger
from ...utils.oss_utils import is_object_key
from ...utils.provider_registry import resolve_provider_backend
from ...utils.system_check import get_ffmpeg_path, get_ffmpeg_install_instructions

logger = get_logger(__name__)

# --- Security helpers ---

# Allowed pattern for IDs used in file paths (UUID hex + hyphens)
_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_\-]+$")


def _validate_safe_id(value: str, label: str = "id") -> str:
    """Ensure a value is safe to embed in file paths / command args (UUID-like)."""
    if not value or not _SAFE_ID_RE.match(value):
        raise ValueError(f"Invalid {label}: contains unsafe characters")
    return value


def _safe_resolve_path(base_dir: str, untrusted_rel: str) -> str:
    """Resolve *untrusted_rel* under *base_dir* and ensure the result stays inside it.

    Prevents path-traversal attacks (e.g. ``../../etc/passwd``).
    Returns the resolved absolute path; raises ValueError on escape attempts.
    """
    base = os.path.realpath(base_dir)
    resolved = os.path.realpath(os.path.join(base, untrusted_rel))
    if not resolved.startswith(base + os.sep):
        raise ValueError(f"Path escapes base directory: {untrusted_rel}")
    return resolved


class DuplicateSeriesTitleError(Exception):
    """Raised when creating/renaming a Series would collide with an existing
    Series title (case-insensitive, whitespace-trimmed). The API maps this to
    HTTP 409 so the client can prompt the user to pick a different name."""

    def __init__(self, title: str):
        self.title = title
        super().__init__(f"Series title already exists: {title}")


class LibraryAssetInUseError(Exception):
    """Raised when a global library asset cannot be hard-deleted because it is
    still referenced by one or more storyboard frames (design Q2 reference
    integrity). Carries the referrers so the API can surface them (HTTP 409).

    ``references`` is a list of dicts, each:
        {"owner_kind": "project"|"series", "owner_id": str,
         "owner_title": Optional[str], "frame_id": str}
    """

    def __init__(
        self, asset_type: str, asset_id: str, references: List[Dict[str, Any]]
    ):
        self.asset_type = asset_type
        self.asset_id = asset_id
        self.references = references
        super().__init__(
            f"Library {asset_type} {asset_id} is referenced by "
            f"{len(references)} storyboard frame(s); refusing to delete "
            f"(pass force=True to delete anyway)."
        )


class ComicGenPipeline:
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.script_processor = ScriptProcessor()
        self.asset_generator = AssetGenerator(self.config.get("assets"))
        self.storyboard_generator = StoryboardGenerator(self.config.get("storyboard"))
        self.video_generator = VideoGenerator(self.config.get("video"))
        self.audio_generator = AudioGenerator(self.config.get("audio"))
        self.export_manager = ExportManager(self.config.get("export"))

        self.data_file = "output/projects.json"
        self.series_data_file = "output/series.json"
        self.library_data_file = "output/library_assets.json"
        self._save_lock = (
            threading.RLock()
        )  # Reentrant lock to prevent concurrent file writes
        self.scripts: Dict[str, Script] = self._load_data()
        self.series_store: Dict[str, Series] = self._load_series_data()
        # Project-independent global asset library (lowest resolver layer).
        self.library_store: GlobalAssetLibrary = self._load_library_data()
        self._repair_series_bindings()
        self._dedupe_episode_shared_entities()
        self._repair_empty_character_media()

        # Extraction preview cache: {project_id: (timestamp, Script)}
        self._extraction_cache: Dict[str, tuple] = {}

        # Task management for async asset generation
        # Format: { task_id: { status: str, progress: int, error: str, script_id: str, asset_id: str, created_at: float } }
        self.asset_generation_tasks: Dict[str, Dict[str, Any]] = {}
        self.video_generation_tasks: Dict[str, Dict[str, Any]] = {}
        # Temporary cache for file import previews (import_id -> text)
        self._import_cache: Dict[str, str] = {}
        # Cached model instances (lazily initialized)
        self._kling_model = None
        self._vidu_model = None
        self._mulerouter_video_model = None

        # Pre-download Demucs model in background so first dub request is fast
        self._demucs_ready = threading.Event()
        self._demucs_error: Optional[str] = None
        threading.Thread(target=self._warmup_demucs_model, daemon=True).start()

        # Recover orphan async tasks. FastAPI BackgroundTasks live in
        # process memory — any restart between submit + execute leaves
        # them permanently `pending` (or `processing` if interrupted
        # mid-call) on disk. We mark such tasks `failed` with a clear
        # reason so the user sees a Retry affordance instead of an
        # eternal spinner. We do NOT auto-resume because re-running a
        # half-completed video task could double-charge providers.
        try:
            self._recover_orphan_tasks()
        except Exception as exc:  # pragma: no cover — defensive
            logger.warning("Orphan task recovery failed: %s", exc)

    _ORPHAN_RECOVERY_REASON = "Backend was restarted while this task was running. Click Retry to run it again."

    def _recover_orphan_tasks(self) -> None:
        """Sweep persisted state for video tasks left in pending/processing.

        FastAPI's BackgroundTasks queue lives entirely in process memory:
        if uvicorn restarts (dev --reload, OOM, OS reboot, ctrl-C) every
        queued processor is gone but the task records on disk still say
        "pending" or "processing". The frontend then shows an eternal
        spinner and the user has no recovery path.

        Strategy: on boot, find every such record and stamp it `failed`
        with a clear, user-readable reason so the existing Retry button
        becomes usable. Auto-resume is intentionally NOT done — a
        half-run video generation may have already incurred provider
        cost and re-running could double-charge.

        Asset / motion-ref tasks live in transient in-process dicts
        (self.asset_generation_tasks etc.) and never persist, so they
        die naturally with the process and don't need recovery.
        """
        STUCK = ("pending", "processing")
        recovered = 0

        for script in self.scripts.values():
            tasks = getattr(script, "video_tasks", None) or []
            for task in tasks:
                if getattr(task, "status", None) in STUCK:
                    task.status = "failed"
                    if not getattr(task, "error", None):
                        try:
                            task.error = self._ORPHAN_RECOVERY_REASON
                        except Exception:
                            pass
                    recovered += 1

        if recovered > 0:
            try:
                self._save_data()
            except Exception:
                logger.warning("Orphan recovery: failed to persist sweep")
            logger.warning(
                "Orphan task recovery: marked %d stuck task(s) as failed.",
                recovered,
            )
        else:
            logger.debug("Orphan task recovery: no stuck tasks found.")

    _MAX_LABEL_LEN = 20

    def annotate_video_task(
        self,
        script_id: str,
        task_id: str,
        is_starred: Optional[bool] = None,
        label: Optional[str] = None,
        clear_label: bool = False,
    ) -> Optional["VideoTask"]:
        """Set the user's review annotations on a video task. Two fields,
        both optional so callers can update either independently:
          - is_starred: shortlist flag, multi-select per shot
          - label: short free-text note (≤20 chars). Pass clear_label=True
            to explicitly remove the label (None on its own means "don't
            change").
        Returns the updated VideoTask, or None if script/task not found
        (caller can decide whether that's a 404)."""
        with self._save_lock:
            script = self.scripts.get(script_id)
            if not script:
                return None
            tasks = getattr(script, "video_tasks", None) or []
            task = next((t for t in tasks if getattr(t, "id", None) == task_id), None)
            if not task:
                return None
            if is_starred is not None:
                task.is_starred = bool(is_starred)
            if clear_label:
                task.label = None
            elif label is not None:
                trimmed = label.strip()[: self._MAX_LABEL_LEN]
                task.label = trimmed or None
            try:
                self._save_data()
            except Exception:
                logger.warning("annotate_video_task: save failed")
            return task

    _T2I_HISTORY_LIMIT = 10
    _MAX_GENERATE_COUNT = 6
    _WORKBENCH_TAB_VALUES = ("t2i_i2v", "direct_r2v")

    def update_frame_workbench(
        self,
        script_id: str,
        frame_id: str,
        workbench_tab_mode: Optional[str] = None,
        t2i_image_urls: Optional[List[str]] = None,
        t2i_selected_index: Optional[int] = None,
        workbench_generate_count: Optional[int] = None,
    ) -> Optional["StoryboardFrame"]:
        """Persist Storyboard R2V workbench state onto a frame.

        Each field is optional; only the ones the caller passes get
        written. The four fields cover everything the per-shot panel
        carries that needs to survive refresh/cross-device:
          - workbench_tab_mode: 't2i_i2v' | 'direct_r2v'
          - t2i_image_urls: full ordered history (caller is the source
            of truth, server clamps to _T2I_HISTORY_LIMIT FIFO)
          - t2i_selected_index: active首帧 index, clamped to range
          - workbench_generate_count: per-shot batch size, clamped to
            [1, _MAX_GENERATE_COUNT]

        Returns the updated StoryboardFrame, or None if the
        script/frame can't be found (caller maps to 404).
        Unknown enum values for workbench_tab_mode are rejected with
        ValueError so a typo doesn't silently persist garbage."""
        with self._save_lock:
            script = self.scripts.get(script_id)
            if not script:
                return None
            frames = getattr(script, "frames", None) or []
            frame = next(
                (f for f in frames if getattr(f, "id", None) == frame_id), None
            )
            if not frame:
                return None
            if workbench_tab_mode is not None:
                if workbench_tab_mode not in self._WORKBENCH_TAB_VALUES:
                    raise ValueError(
                        f"workbench_tab_mode must be one of {self._WORKBENCH_TAB_VALUES}, "
                        f"got {workbench_tab_mode!r}",
                    )
                frame.workbench_tab_mode = workbench_tab_mode
            if t2i_image_urls is not None:
                # Filter empties + cap FIFO so the client can't grow the
                # list unbounded by repeated calls. The client also caps
                # at the same limit, but defense in depth.
                cleaned = [
                    u for u in t2i_image_urls if isinstance(u, str) and u.strip()
                ]
                if len(cleaned) > self._T2I_HISTORY_LIMIT:
                    cleaned = cleaned[-self._T2I_HISTORY_LIMIT :]
                frame.t2i_image_urls = cleaned
            if t2i_selected_index is not None:
                # Clamp against the resulting URL list, not whatever was
                # there before — t2i_image_urls may have been written
                # this same call.
                urls = frame.t2i_image_urls or []
                if not urls:
                    frame.t2i_selected_index = 0
                else:
                    frame.t2i_selected_index = max(
                        0, min(int(t2i_selected_index), len(urls) - 1)
                    )
            if workbench_generate_count is not None:
                frame.workbench_generate_count = max(
                    1, min(int(workbench_generate_count), self._MAX_GENERATE_COUNT)
                )
            frame.updated_at = time.time()
            try:
                self._save_data()
            except Exception:
                logger.warning("update_frame_workbench: save failed")
            return frame

    def upload_t2i_frame(
        self,
        script_id: str,
        frame_id: str,
        file_path: str,
    ) -> Optional["StoryboardFrame"]:
        """Append an uploaded image to a frame's T2I history and auto-select it.

        Mirrors `update_frame_workbench`'s clamping rules (≤ _T2I_HISTORY_LIMIT
        FIFO; t2i_selected_index → index of the newly appended URL). Caller is
        expected to have already saved the file under output/uploads/ and pass
        the relative URL path the frontend can resolve via /files.

        Returns the updated frame, or None if script/frame can't be found.
        """
        with self._save_lock:
            script = self.scripts.get(script_id)
            if not script:
                return None
            frames = getattr(script, "frames", None) or []
            frame = next(
                (f for f in frames if getattr(f, "id", None) == frame_id), None
            )
            if not frame:
                return None
            current = list(getattr(frame, "t2i_image_urls", None) or [])
            current.append(file_path)
            # Same FIFO cap as update_frame_workbench so uploads can't grow
            # the history unbounded either.
            if len(current) > self._T2I_HISTORY_LIMIT:
                current = current[-self._T2I_HISTORY_LIMIT :]
            frame.t2i_image_urls = current
            # Newly uploaded image becomes the active首帧 — Issue 10 design
            # requires the upload immediately unlocks Step 2.
            frame.t2i_selected_index = len(current) - 1
            frame.updated_at = time.time()
            try:
                self._save_data()
            except Exception:
                logger.warning("upload_t2i_frame: save failed")
            return frame

    def mark_video_task_failed(
        self, script_id: str, task_id: str, error_message: str
    ) -> bool:
        """Belt-and-suspenders setter used by BG-task wrappers when an
        exception escapes the pipeline's own try/except. Writes
        status='failed' + error so the UI never sees an eternal
        spinner. Also used by the cancel endpoint. Returns True when a
        task was found and marked."""
        with self._save_lock:
            script = self.scripts.get(script_id)
            if not script:
                return False
            tasks = getattr(script, "video_tasks", None) or []
            task = next((t for t in tasks if getattr(t, "id", None) == task_id), None)
            if not task:
                return False
            if getattr(task, "status", None) == "completed":
                # Already successfully completed — don't downgrade on a
                # spurious wrapper exception or a late cancel.
                return False
            task.status = "failed"
            try:
                if not getattr(task, "error", None):
                    task.error = error_message
            except Exception:
                pass
            try:
                self._save_data()
            except Exception:
                logger.warning("mark_video_task_failed: save failed")
            return True

    def _resolve_video_backend(self, model_name: str) -> str:
        try:
            return resolve_provider_backend(model_name)
        except (KeyError, ValueError):
            logger.debug(
                "Provider backend not registered for video model %s, defaulting to dashscope.",
                model_name,
            )
            return "dashscope"
        except Exception as e:
            logger.warning(
                "Unexpected error resolving provider backend for video model %s: %s. "
                "Falling back to dashscope.",
                model_name,
                e,
            )
            return "dashscope"

    # ... (existing methods)

    def export_project(self, script_id: str, options: Dict[str, Any]) -> str:
        """Step 7: Export project to final video."""
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        export_url = self.export_manager.render_project(script, options)
        return export_url

    def get_script(self, script_id: str) -> Optional[Script]:
        return self.scripts.get(script_id)

    def get_asset_prompt_preview(self, asset_id: str) -> Optional[Dict[str, Any]]:
        return getattr(self.asset_generator, "last_prompts", {}).get(asset_id)

    @property
    def task_manager(self) -> BackgroundTaskManager:
        manager = getattr(self, "_task_manager", None)
        if manager is None:
            manager = BackgroundTaskManager()
            self._task_manager = manager
        return manager

    def _load_data(self) -> Dict[str, Script]:
        if not os.path.exists(self.data_file):
            return {}
        try:
            with open(self.data_file, "r") as f:
                data = json.load(f)
                return {k: Script(**v) for k, v in data.items()}
        except Exception as e:
            logger.error(f"Failed to load data: {e}")
            return {}

    def _save_data(self):
        """Save data with thread lock to prevent concurrent write issues."""
        with self._save_lock:
            try:
                os.makedirs(os.path.dirname(self.data_file), exist_ok=True)
                with open(self.data_file, "w") as f:
                    json.dump(
                        {k: v.dict() for k, v in self.scripts.items()}, f, indent=2
                    )
            except Exception as e:
                logger.error(f"Failed to save data: {e}")

    def _repair_series_bindings(self):
        """Reconcile Series ↔ Script references on load.

        Two integrity checks run here:
        1. An episode listed in ``series.episode_ids`` but missing from
           ``projects.json`` is a dangling reference (historically produced by
           an import flow that saved series before projects). Drop it so the
           series no longer advertises episodes that resolve to "not found".
        2. A script whose ``series_id`` points at a series that no longer
           exists would otherwise disappear from the workspace (it is not
           standalone and has no visible group). Clear the dangling binding.

        Repairs are persisted so this is a one-time cleanup per bad record.
        """
        repaired_projects = False
        repaired_series = False
        valid_series_ids = set(self.series_store.keys())

        for series_id, series in self.series_store.items():
            kept: List[str] = []
            for ep_id in series.episode_ids:
                script = self.scripts.get(ep_id)
                if script is None:
                    repaired_series = True
                    logger.warning(
                        f"Dropping dangling episode reference {ep_id} "
                        f"from series {series_id}"
                    )
                    continue
                kept.append(ep_id)
                if not script.series_id:
                    script.series_id = series_id
                    if not script.episode_number:
                        script.episode_number = series.episode_ids.index(ep_id) + 1
                    repaired_projects = True
                    logger.info(
                        f"Repaired series binding: episode {ep_id} → series {series_id}"
                    )
            if len(kept) != len(series.episode_ids):
                series.episode_ids = kept

        for script in self.scripts.values():
            if script.series_id and script.series_id not in valid_series_ids:
                logger.warning(
                    f"Clearing dangling series binding on project {script.id} "
                    f"(series {script.series_id} missing)"
                )
                script.series_id = None
                script.episode_number = None
                repaired_projects = True

        if repaired_projects:
            self._save_data()
        if repaired_series:
            self._save_series_data()

    def create_project(
        self,
        title: str,
        text: str,
        skip_analysis: bool = False,
        workflow_mode: str = "i2v_legacy",
        series_id: Optional[str] = None,
    ) -> Script:
        """Step 1: Parse novel and create project.

        When `series_id` is provided the new project is bound as the next
        episode of that existing series (episode_number = current max
        episode number in the series + 1) via the same
        `add_episode_to_series` mechanism used elsewhere. When `series_id`
        is None the behavior is the original standalone-project path,
        bit-for-bit unchanged.
        """
        series_obj = self.series_store.get(series_id) if series_id else None
        world_context = self._world_bible_context(series_obj)
        if skip_analysis:
            script = self.script_processor.create_draft_script(title, text)
        else:
            script = self.script_processor.parse_novel(
                title, text, world_context=world_context
            )

        script.workflow_mode = workflow_mode
        self.scripts[script.id] = script
        self._save_data()

        # Optional series binding (T9). Reuses add_episode_to_series so the
        # episode_ids / series_id / episode_number wiring matches every
        # other "attach episode to series" path. add_episode_to_series
        # mutates the in-memory script in place (same object reference) and
        # persists both projects.json and series.json.
        if series_id:
            series = self.series_store.get(series_id)
            if not series:
                raise ValueError("Series not found")
            existing = self.get_series_episodes(series_id)
            max_ep = max(
                [ep.episode_number for ep in existing if ep.episode_number] or [0]
            )
            self.add_episode_to_series(series_id, script.id, episode_number=max_ep + 1)
        if self._merge_shared_entities(script):
            self._save_data()
        return script

    def extract_preview(self, script_id: str, text: str) -> Script:
        """Run entity extraction without saving. Cache result for subsequent apply."""
        existing_script = self.scripts.get(script_id)
        if not existing_script:
            raise ValueError("Script not found")
        custom_extraction = getattr(
            getattr(existing_script, "prompt_config", None), "entity_extraction", ""
        )
        series_obj = (
            self.series_store.get(existing_script.series_id)
            if existing_script.series_id
            else None
        )
        task_id = self.task_manager.register(
            kind="extraction",
            title=f"提取实体 · {existing_script.title}",
            project_id=script_id,
        )

        def _progress(current: int, total: int, message: str) -> None:
            percent = int(current / total * 100) if total else 0
            self.task_manager.update(task_id, progress=percent, message=message)

        try:
            new_script = self.script_processor.parse_novel(
                existing_script.title,
                text,
                custom_extraction,
                world_context=self._world_bible_context(series_obj),
                progress_callback=_progress,
            )
            self._merge_shared_entities(new_script)
            self._extraction_cache[script_id] = (time.time(), new_script)
            self.task_manager.finish(task_id, "completed")
            return new_script
        except Exception as exc:
            self.task_manager.finish(task_id, "failed", error=str(exc))
            raise

    def reparse_project(
        self, script_id: str, text: str, preserve_frames: bool = False
    ) -> Script:
        """Re-parse the text for an existing project, replacing all entities.

        When preserve_frames=True, existing storyboard frames are carried over
        and their entity references are remapped to the freshly parsed ids
        (default False — frames are rebuilt from scratch)."""
        existing_script = self.scripts.get(script_id)
        if not existing_script:
            raise ValueError("Script not found")

        # Use cached extraction if available (from extract_preview)
        cached = self._extraction_cache.pop(script_id, None)
        if cached and (time.time() - cached[0]) < 300:
            new_script = cached[1]
        else:
            custom_extraction = getattr(
                getattr(existing_script, "prompt_config", None), "entity_extraction", ""
            )
            series_obj = (
                self.series_store.get(existing_script.series_id)
                if existing_script.series_id
                else None
            )
            new_script = self.script_processor.parse_novel(
                existing_script.title,
                text,
                custom_extraction,
                world_context=self._world_bible_context(series_obj),
            )

        # Preserve the original script ID and timestamps
        new_script.id = existing_script.id
        new_script.created_at = existing_script.created_at
        new_script.updated_at = time.time()

        # Preserve project-level settings
        new_script.art_direction = existing_script.art_direction
        new_script.model_settings = existing_script.model_settings
        new_script.style_preset = existing_script.style_preset
        new_script.style_prompt = existing_script.style_prompt
        new_script.merged_video_url = existing_script.merged_video_url
        new_script.workflow_mode = existing_script.workflow_mode
        # Preserve series binding — the freshly parsed Script defaults
        # series_id/episode_number to None, which would orphan an episode
        # mid-reparse and break the Reconcile suggestions endpoint
        # (it returns [] for any project without a series_id). Same for
        # prompt_config, default_generation_mode, bgm_url, mix_settings —
        # all project-level fields unrelated to entity extraction.
        # custom_voices lives on Series, NOT Script — do not touch it here.
        new_script.series_id = existing_script.series_id
        new_script.episode_number = existing_script.episode_number
        new_script.prompt_config = existing_script.prompt_config
        new_script.default_generation_mode = existing_script.default_generation_mode
        new_script.bgm_url = existing_script.bgm_url
        new_script.mix_settings = existing_script.mix_settings

        # Preserve already-generated media: match entities by name + aliases and
        # carry over images/videos/lock/voice state. Only text-derived fields
        # (name/description/…) come from the fresh parse.
        id_map = self._merge_entity_assets(existing_script, new_script)
        drop_map = self._merge_shared_entities(new_script)

        if preserve_frames and existing_script.frames:
            from copy import deepcopy

            remapped = []
            for frame in existing_script.frames:
                cloned = deepcopy(frame)
                sid = id_map.get(cloned.scene_id, cloned.scene_id)
                cloned.scene_id = drop_map.get(sid, sid)
                cloned.character_ids = [
                    drop_map.get(id_map.get(cid, cid), id_map.get(cid, cid))
                    for cid in cloned.character_ids
                ]
                cloned.prop_ids = [
                    drop_map.get(id_map.get(pid, pid), id_map.get(pid, pid))
                    for pid in cloned.prop_ids
                ]
                remapped.append(cloned)
            new_script.frames = remapped
            logger.info("Preserved %d storyboard frames across reparse", len(remapped))

        # Replace the script in memory
        self.scripts[script_id] = new_script
        self._save_data()
        return new_script

    _CHAR_ASSET_FIELDS = (
        "reference_sheet",
        "disposition",
        "full_body",
        "three_views",
        "head_shot",
        "full_body_image_url",
        "full_body_prompt",
        "full_body_asset",
        "three_view_image_url",
        "three_view_prompt",
        "three_view_asset",
        "headshot_image_url",
        "headshot_prompt",
        "headshot_asset",
        "video_assets",
        "video_prompt",
        "image_url",
        "avatar_url",
        "is_consistent",
        "full_body_updated_at",
        "three_view_updated_at",
        "headshot_updated_at",
        "persona",
        "voice_id",
        "voice_name",
        "voice_speed",
        "voice_pitch",
        "voice_volume",
        "voice_origin",
        "locked",
        "starred",
        "status",
    )
    _SCENE_ASSET_FIELDS = (
        "image_url",
        "image_asset",
        "video_assets",
        "video_prompt",
        "locked",
        "starred",
        "status",
    )
    _PROP_ASSET_FIELDS = (
        "video_url",
        "audio_url",
        "sfx_url",
        "bgm_url",
        "image_url",
        "image_asset",
        "video_assets",
        "video_prompt",
        "locked",
        "starred",
        "status",
    )

    @staticmethod
    def _entity_keys(entity) -> set:
        import re as _re

        keys = set()
        name = (getattr(entity, "name", "") or "").strip().lower()
        stage = (getattr(entity, "stage", "") or "").strip().lower()
        if name:
            keys.add(name)
        if stage:
            # Same persona, different stage must NOT collapse into one key.
            base = _re.split(r"[（(]", name)[0].strip() if name else ""
            if base:
                keys.add(f"{base}::{stage}")
            if name:
                keys.add(f"{name}::{stage}")
        elif name:
            base = _re.split(r"[（(]", name)[0].strip()
            if base:
                keys.add(base)
        for alias in getattr(entity, "aliases", None) or []:
            alias = (alias or "").strip().lower()
            if alias:
                keys.add(alias)
        return keys

    def _merge_entity_assets(self, old_script, new_script) -> dict:
        """Carry generated media across a reparse by name/alias matching.
        Returns {old_entity_id: new_entity_id} for reference remapping."""
        groups = (
            (old_script.characters, new_script.characters, self._CHAR_ASSET_FIELDS),
            (old_script.scenes, new_script.scenes, self._SCENE_ASSET_FIELDS),
            (old_script.props, new_script.props, self._PROP_ASSET_FIELDS),
        )
        char_matches = {}
        id_map = {}
        for old_pool, new_pool, fields in groups:
            used = set()
            for new_entity in new_pool:
                new_keys = self._entity_keys(new_entity)
                match = None
                for old_entity in old_pool:
                    if old_entity.id in used:
                        continue
                    if new_keys & self._entity_keys(old_entity):
                        match = old_entity
                        break
                if match is None:
                    continue
                used.add(match.id)
                char_matches[new_entity.id] = match
                id_map[match.id] = new_entity.id
                for field in fields:
                    if hasattr(match, field) and hasattr(new_entity, field):
                        try:
                            setattr(new_entity, field, getattr(match, field))
                        except Exception:
                            logger.warning("Failed to carry over asset field %s", field)

        # Remap variant links (base_character_id) old-id → new-id.
        new_ids = {getattr(old, "id"): new_id for new_id, old in char_matches.items()}
        for new_entity in new_script.characters:
            old = char_matches.get(new_entity.id)
            if old is None:
                continue
            old_base = getattr(old, "base_character_id", None)
            if old_base and not new_entity.base_character_id:
                new_entity.base_character_id = new_ids.get(old_base)
        return id_map

    def _entity_has_media(self, entity, pool_attr: str) -> bool:
        if pool_attr == "characters":
            rs = getattr(entity, "reference_sheet", None)
            if rs and getattr(rs, "image_variants", None):
                return True
            return bool(
                getattr(entity, "image_url", None)
                or getattr(entity, "full_body_image_url", None)
            )
        ia = getattr(entity, "image_asset", None)
        if ia and getattr(ia, "variants", None):
            return True
        return bool(getattr(entity, "image_url", None))

    def library_asset_is_relevant(self, script, asset, asset_type: str) -> bool:
        """A global-library asset belongs in this episode only when the episode
        actually mentions it (name/alias in the script) or a frame references
        its id. Prevents every global asset from appearing in every episode."""
        if script is None or asset is None:
            return False
        ref_ids = set()
        for frame in getattr(script, "frames", []) or []:
            if getattr(frame, "scene_id", None):
                ref_ids.add(frame.scene_id)
            ref_ids.update(getattr(frame, "character_ids", []) or [])
            ref_ids.update(getattr(frame, "prop_ids", []) or [])
        if getattr(asset, "id", None) in ref_ids:
            return True

        parts = [
            getattr(script, "title", "") or "",
            getattr(script, "original_text", "") or "",
        ]
        for frame in getattr(script, "frames", []) or []:
            for attr in (
                "action_description",
                "visual_description",
                "dialogue",
                "action_summary",
            ):
                value = getattr(frame, attr, None)
                if value:
                    parts.append(str(value))
        for attr in ("characters", "scenes", "props"):
            for entity in getattr(script, attr, []) or []:
                parts.append(getattr(entity, "name", "") or "")
                parts.extend(getattr(entity, "aliases", []) or [])
        blob = " ".join(parts).casefold()
        keys = {str(getattr(asset, "name", "") or "").strip().casefold()}
        keys.update(
            str(a).strip().casefold() for a in (getattr(asset, "aliases", []) or [])
        )
        return any(k and k in blob for k in keys)

    def _copy_shared_media(self, entity, match, fields) -> None:
        """Copy media/metadata from a global match into the episode entity."""
        from copy import deepcopy

        for field in fields:
            if hasattr(match, field) and hasattr(entity, field):
                try:
                    setattr(entity, field, deepcopy(getattr(match, field)))
                except Exception:
                    logger.warning("Failed to copy shared field %s", field)
        if not getattr(entity, "aliases", None):
            entity.aliases = list(getattr(match, "aliases", []) or [])
        for extra in ("voice_id", "voice_name", "clothing", "prompt_en", "disposition"):
            if not getattr(entity, extra, None) and getattr(match, extra, None):
                try:
                    setattr(entity, extra, deepcopy(getattr(match, extra)))
                except Exception:
                    pass

    def _merge_entity_metadata(self, target, source) -> None:
        """Merge fresh extraction metadata into an existing shared asset.

        Media stays untouched; text/structured fields are refreshed so a
        re-extraction actually applies new prompts, location_group,
        object_prompt_en, asset_kind, stage, etc. to existing series assets.
        """
        if target is None or source is None:
            return
        target.aliases = list(
            dict.fromkeys(
                (getattr(target, "aliases", None) or [])
                + (getattr(source, "aliases", None) or [])
            )
        )
        for attr in (
            "description",
            "prompt_en",
            "object_prompt_en",
            "context",
            "location_group",
            "asset_kind",
            "material",
            "color",
            "scale",
            "stage",
            "persona",
            "disposition",
            "clothing",
            "voice_id",
        ):
            sv = getattr(source, attr, None)
            tv = getattr(target, attr, None)
            if not sv:
                continue
            if not tv or (
                attr in ("description", "prompt_en", "object_prompt_en")
                and len(str(sv)) > len(str(tv))
            ):
                setattr(target, attr, sv)
        rank = {"主角": 4, "重要配角": 3, "配角": 2, "龙套": 1}
        if rank.get(str(getattr(source, "role", "") or ""), 0) > rank.get(
            str(getattr(target, "role", "") or ""), 0
        ):
            target.role = source.role
        for attr in ("age", "gender", "object_count", "time_of_day", "lighting_mood"):
            if not getattr(target, attr, None) and getattr(source, attr, None):
                setattr(target, attr, getattr(source, attr))
        if hasattr(target, "visual_weight"):
            target.visual_weight = max(
                getattr(target, "visual_weight", 0) or 0,
                getattr(source, "visual_weight", 0) or 0,
            )

    def _merge_entity_pools(self, local: List[Any], *shared_pools) -> List[Any]:
        """Layer asset pools by id AND name/alias, so a shared asset whose id
        differs from an episode-local copy (same name) never renders twice."""
        merged = list(local)
        ids = {getattr(x, "id", None) for x in merged}
        key_sets = [self._entity_keys(x) for x in merged]
        for pool in shared_pools:
            for entity in pool or []:
                eid = getattr(entity, "id", None)
                if eid in ids:
                    continue
                keys = self._entity_keys(entity)
                if any(keys & existing for existing in key_sets):
                    continue
                merged.append(entity)
                ids.add(eid)
                key_sets.append(keys)
        return merged

    def _merge_shared_entities(self, script) -> Dict[str, str]:
        """Reuse series/global assets during extraction instead of duplicating.

        Newly parsed entities that match a shared asset by name/alias (and do
        not already own media) are dropped from the episode, so the merged
        read-time view (Episode → Series → Global) shows the shared asset only
        once. Entities that already carry episode media are kept as overrides.
        Returns {dropped_entity_id: shared_entity_id} for frame remapping.
        """
        series = self.series_store.get(script.series_id) if script.series_id else None
        groups = (
            (
                "characters",
                (getattr(series, "characters", []) if series else [])
                + list(getattr(self.library_store, "characters", []) or []),
            ),
            (
                "scenes",
                (getattr(series, "scenes", []) if series else [])
                + list(getattr(self.library_store, "scenes", []) or []),
            ),
            (
                "props",
                (getattr(series, "props", []) if series else [])
                + list(getattr(self.library_store, "props", []) or []),
            ),
        )
        drop_map: Dict[str, str] = {}
        series_dirty = False
        series_id_sets = {
            "characters": {
                c.id for c in (getattr(series, "characters", []) if series else [])
            },
            "scenes": {s.id for s in (getattr(series, "scenes", []) if series else [])},
            "props": {p.id for p in (getattr(series, "props", []) if series else [])},
        }
        field_map = {
            "characters": self._CHAR_ASSET_FIELDS,
            "scenes": self._SCENE_ASSET_FIELDS,
            "props": self._PROP_ASSET_FIELDS,
        }
        for pool_attr, shared_pool in groups:
            new_pool = list(getattr(script, pool_attr, []) or [])
            kept = []
            for entity in new_pool:
                keys = self._entity_keys(entity)
                match = next(
                    (
                        s
                        for s in shared_pool
                        if keys & self._entity_keys(s)
                        and self._entity_has_media(s, pool_attr)
                    ),
                    None,
                )
                if match is not None and not self._entity_has_media(entity, pool_attr):
                    if match.id in series_id_sets[pool_attr]:
                        self._merge_entity_metadata(match, entity)
                        series_dirty = True
                        drop_map[entity.id] = match.id
                        continue
                    # Global match: auto-import its media into this episode so
                    # the asset is local/editable/generatable here.
                    self._copy_shared_media(entity, match, field_map[pool_attr])
                    logger.info(
                        "Auto-imported global %s '%s' into episode",
                        pool_attr,
                        getattr(entity, "name", ""),
                    )
                kept.append(entity)
            setattr(script, pool_attr, kept)
        if drop_map:
            logger.info(
                "Reused %d series/global shared assets during extraction", len(drop_map)
            )
        if series_dirty:
            self._save_series_data()
        return drop_map

    def _world_bible_context(self, series) -> str:
        """Compact, prompt-ready summary of the series worldview."""
        if not series:
            return ""
        wb = getattr(series, "world_bible", None)
        if not isinstance(wb, dict) or not wb:
            return ""
        labels = (
            ("era", "时代背景"),
            ("worldview", "世界观"),
            ("stages", "世界阶段"),
            ("cultivation_realm", "修炼境界"),
            ("geography", "地理/场景"),
            ("factions", "势力/宗门"),
            ("architecture", "建筑"),
            ("costume", "服饰"),
            ("props_artifacts", "法宝/器物"),
            ("customs", "风俗禁忌"),
            ("visual_style", "视觉风格"),
            ("positive_anchors", "必须出现的视觉锚点"),
            ("forbidden", "禁止出现"),
        )
        parts = []
        if wb.get("summary"):
            parts.append(f"总览: {wb['summary']}")
        for key, label in labels:
            value = wb.get(key)
            if isinstance(value, (list, tuple)):
                value = "、".join(str(v) for v in value[:20] if v)
            elif isinstance(value, dict):
                value = "；".join(f"{k}: {v}" for k, v in value.items() if v)
            if value:
                parts.append(f"{label}: {value}")
        return "\n".join(parts)[:2500]

    def _world_bible_asset_anchors(self, series) -> str:
        """Short visual anchors appended to image prompts."""
        if not series:
            return ""
        wb = getattr(series, "world_bible", None)
        if not isinstance(wb, dict):
            return ""
        values = []
        for key in ("positive_anchors", "costume", "architecture", "visual_style"):
            value = wb.get(key)
            if isinstance(value, (list, tuple)):
                value = ", ".join(str(v) for v in value[:12] if v)
            if value:
                values.append(str(value))
        return ", ".join(values)[:600]

    def _previous_episode_context(self, script) -> str:
        """Previous episode summary/frames for cross-chapter continuity."""
        if not script or not getattr(script, "series_id", None):
            return ""
        series = self.series_store.get(script.series_id)
        if not series:
            return ""
        episodes = [self.scripts.get(eid) for eid in (series.episode_ids or [])]
        episodes = [e for e in episodes if e is not None]
        episodes.sort(key=lambda e: (e.episode_number or 0, e.created_at or 0))
        idx = next((i for i, e in enumerate(episodes) if e.id == script.id), -1)
        if idx <= 0:
            return ""
        prev = episodes[idx - 1]
        summary = getattr(prev, "last_episode_summary_cache", None)
        if not summary:
            lines = []
            for frame in (prev.frames or [])[-8:]:
                text = frame.action_description or frame.visual_description
                if text:
                    lines.append(text)
            summary = "；".join(lines)
        if not summary:
            return f"上一集《{prev.title}》（无可用摘要）"
        return f"上一集《{prev.title}》：{summary[:1500]}"

    def _entity_media_urls(self, entity, pool_attr: str) -> set:
        urls = set()
        if pool_attr == "characters":
            rs = getattr(entity, "reference_sheet", None)
            for v in getattr(rs, "image_variants", None) or []:
                if getattr(v, "url", None):
                    urls.add(v.url)
            for attr in ("image_url", "full_body_image_url"):
                u = getattr(entity, attr, None)
                if u:
                    urls.add(u)
        else:
            ia = getattr(entity, "image_asset", None)
            for v in getattr(ia, "variants", None) or []:
                if getattr(v, "url", None):
                    urls.add(v.url)
            u = getattr(entity, "image_url", None)
            if u:
                urls.add(u)
        return urls

    def _dedupe_episode_shared_entities(self) -> None:
        """One-time cleanup: drop episode-local copies of shared assets.

        Older import/merge passes copied shared media into episode entities,
        producing duplicate cards. If a local entity matches a shared asset by
        name/alias and its media is empty or a subset of the shared media, the
        local copy is removed so the shared asset is the single source.
        """
        changed = False
        for script in list(self.scripts.values()):
            series = (
                self.series_store.get(script.series_id) if script.series_id else None
            )
            for pool_attr in ("characters", "scenes", "props"):
                pool = list(getattr(script, pool_attr, []) or [])
                shared_pool = (getattr(series, pool_attr, []) if series else []) + list(
                    getattr(self.library_store, pool_attr, []) or []
                )
                if not shared_pool:
                    continue
                kept = []
                for entity in pool:
                    local_urls = self._entity_media_urls(entity, pool_attr)
                    keys = self._entity_keys(entity)
                    duplicate = False
                    for shared in shared_pool:
                        if not (keys & self._entity_keys(shared)):
                            continue
                        shared_urls = self._entity_media_urls(shared, pool_attr)
                        if not shared_urls:
                            continue
                        if not local_urls or local_urls <= shared_urls:
                            duplicate = True
                            break
                    if duplicate:
                        changed = True
                        logger.info(
                            "Dropping duplicate local %s %s (shared asset reused)",
                            pool_attr,
                            getattr(entity, "name", ""),
                        )
                    else:
                        kept.append(entity)
                setattr(script, pool_attr, kept)
        if changed:
            self._save_data()

    def _repair_empty_character_media(self) -> None:
        """If the R2V reference sheet is empty, purge stale legacy media.

        Older deletes removed reference_sheet variants but left image_url /
        avatar_url / legacy full-body URLs behind, so the card kept showing an
        image even though the workbench had 0 candidates. Clear those once so
        the asset becomes genuinely empty and is picked up by batch generation.
        """

        def needs_clear(asset) -> bool:
            rs = getattr(asset, "reference_sheet", None)
            if rs is None or getattr(rs, "image_variants", None):
                return False
            for attr in (
                "image_url",
                "avatar_url",
                "full_body_image_url",
                "three_view_image_url",
                "headshot_image_url",
            ):
                if getattr(asset, attr, None):
                    return True
            for attr in (
                "full_body",
                "three_views",
                "head_shot",
                "full_body_asset",
                "three_view_asset",
                "headshot_asset",
            ):
                unit = getattr(asset, attr, None)
                if unit is None:
                    continue
                if getattr(unit, "image_variants", None) or getattr(
                    unit, "variants", None
                ):
                    return True
            return False

        changed_data = changed_series = changed_library = False
        for script in self.scripts.values():
            if (getattr(script, "workflow_mode", "") or "") != "r2v":
                continue
            for character in script.characters:
                if needs_clear(character):
                    self._clear_character_media_fallbacks(character)
                    changed_data = True
        for series in self.series_store.values():
            if (getattr(series, "workflow_mode", "") or "") != "r2v":
                continue
            for character in series.characters:
                if needs_clear(character):
                    self._clear_character_media_fallbacks(character)
                    changed_series = True
        for character in self.library_store.characters:
            if needs_clear(character):
                self._clear_character_media_fallbacks(character)
                changed_library = True
        if changed_data:
            self._save_data()
        if changed_series:
            self._save_series_data()
        if changed_library:
            self._save_library_data()
        if changed_data or changed_series or changed_library:
            logger.info(
                "Cleared stale legacy media on empty reference sheets "
                "(episodes=%s, series=%s, library=%s)",
                changed_data,
                changed_series,
                changed_library,
            )

    def generate_assets(self, script_id: str) -> Script:
        """Step 2: Generate character and scene assets (Batch)."""
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        logger.info(f"Generating assets for script {script.id}")

        # Sort characters: Base characters first (those without base_character_id)
        sorted_chars = sorted(
            script.characters, key=lambda c: 0 if not c.base_character_id else 1
        )

        for char in sorted_chars:
            self.generate_asset(script_id, char.id, "character")

        for scene in script.scenes:
            self.generate_asset(script_id, scene.id, "scene")

        for prop in script.props:
            self.generate_asset(script_id, prop.id, "prop")

        self._save_data()
        return script

    def _asset_primary_image_url(self, asset, asset_type: str):
        if asset_type == "character":
            rs = getattr(asset, "reference_sheet", None)
            variants = getattr(rs, "image_variants", None) if rs else None
            if variants:
                sel = next(
                    (
                        v
                        for v in variants
                        if v.id == getattr(rs, "selected_image_id", None)
                    ),
                    None,
                )
                return (sel or variants[0]).url
            return getattr(asset, "image_url", None) or getattr(
                asset, "full_body_image_url", None
            )
        ia = getattr(asset, "image_asset", None)
        variants = getattr(ia, "variants", None) if ia else None
        if variants:
            sel = next(
                (v for v in variants if v.id == getattr(ia, "selected_id", None)), None
            )
            return (sel or variants[0]).url
        return getattr(asset, "image_url", None)

    def _localize_style_reference(self, url: Optional[str]) -> Optional[str]:
        if not url:
            return None
        if url.startswith("http://") or url.startswith("https://"):
            try:
                import requests

                ext = url.split("?")[0].rsplit(".", 1)[-1].lower()
                if ext not in ("png", "jpg", "jpeg", "webp"):
                    ext = "png"
                path = os.path.join(
                    "output/uploads", f"style_ref_{uuid.uuid4().hex[:10]}.{ext}"
                )
                os.makedirs(os.path.dirname(path), exist_ok=True)
                resp = requests.get(url, timeout=30)
                if resp.status_code == 200 and len(resp.content) > 1024:
                    with open(path, "wb") as f:
                        f.write(resp.content)
                    return path
            except Exception as e:
                logger.warning("Failed to download style reference %s: %s", url, e)
            return None
        if os.path.exists(url):
            return url
        candidate = os.path.join("output", url.lstrip("/"))
        return candidate if os.path.exists(candidate) else None

    def _entity_age_value(self, entity) -> Optional[int]:
        import re as _re

        match = _re.search(r"\d+", str(getattr(entity, "age", "") or ""))
        if match:
            return int(match.group())
        blob = f"{getattr(entity, 'description', '') or ''} {getattr(entity, 'clothing', '') or ''}"
        if any(
            k in blob
            for k in (
                "老年",
                "老妇",
                "老头",
                "老者",
                "老翁",
                "苍老",
                "年长",
                "年迈",
                "花白",
                "白发",
                "银发",
                "老丈",
                "老汉",
                "老先生",
            )
        ):
            return 65
        if any(
            k in blob for k in ("中年", "妇人", "妇女", "农夫", "农妇", "大叔", "大婶")
        ):
            return 45
        if any(k in blob for k in ("少女", "少年", "青年", "小伙", "姑娘")):
            return 20
        if any(k in blob for k in ("孩童", "小孩", "幼童")):
            return 10
        return None

    def _entity_gender_value(self, entity) -> str:
        value = (getattr(entity, "gender", "") or "").lower()
        if value:
            return value
        name = getattr(entity, "name", "") or ""
        blob = f"{name} {getattr(entity, 'description', '') or ''} {getattr(entity, 'clothing', '') or ''}"
        if any(
            k in name
            for k in (
                "母",
                "妇",
                "娘",
                "姐",
                "妹",
                "婆",
                "姑",
                "女",
                "妻",
                "妃",
                "后",
                "公主",
                "侍女",
            )
        ):
            return "female"
        if any(
            k in name
            for k in (
                "父",
                "公",
                "爷",
                "叔",
                "伯",
                "兄",
                "弟",
                "男",
                "汉",
                "夫",
                "和尚",
                "道士",
            )
        ):
            return "male"
        if any(
            k in blob
            for k in (
                "妇人",
                "妇女",
                "女子",
                "少女",
                "女人",
                "妻子",
                "母亲",
                "姑娘",
                "她",
            )
        ):
            return "female"
        if any(k in blob for k in ("男子", "少年", "男人", "丈夫", "父亲", "他")):
            return "male"
        return ""

    def _filter_style_ref_candidates(self, candidates, target):
        """Avoid pulling a young protagonist's face into an elderly/龙套 asset.

        Style references are meant to guide rendering, not identity. Gender
        mismatch and large age gaps bias the output too strongly, so skip
        those; prefer the same role tier and similar age.
        """
        t_role = (getattr(target, "role", "") or "").strip()
        t_gender = self._entity_gender_value(target)
        t_age = self._entity_age_value(target)
        scored = []
        for candidate in candidates:
            c_gender = self._entity_gender_value(candidate)
            if t_gender and c_gender:
                t_male = "男" in t_gender or "male" in t_gender
                c_male = "男" in c_gender or "male" in c_gender
                t_female = "女" in t_gender or "female" in t_gender
                c_female = "女" in c_gender or "female" in c_gender
                if (t_male and c_female) or (t_female and c_male):
                    continue
            c_age = self._entity_age_value(candidate)
            if t_age is not None and t_age >= 40 and c_age is not None and c_age < 30:
                continue
            score = 0
            if t_role and (getattr(candidate, "role", "") or "").strip() == t_role:
                score += 3
            if t_gender and c_gender:
                score += 1
            if t_age is not None and c_age is not None and abs(t_age - c_age) <= 10:
                score += 2
            scored.append((score, candidate))
        scored.sort(key=lambda item: -item[0])
        if t_gender:
            t_male = "男" in t_gender or "male" in t_gender
            t_female = "女" in t_gender or "female" in t_gender
            same_gender = []
            for score, candidate in scored:
                cg = self._entity_gender_value(candidate)
                if not cg:
                    continue
                c_male = "男" in cg or "male" in cg
                c_female = "女" in cg or "female" in cg
                if (t_male and c_male) or (t_female and c_female):
                    same_gender.append((score, candidate))
            if not same_gender:
                return []
            scored = same_gender
        if t_role in ("龙套", "群演", "路人"):
            same_role = [
                c for _, c in scored if (getattr(c, "role", "") or "").strip() == t_role
            ]
            return same_role
        return [c for _, c in scored]

    def collect_location_reference_paths(
        self, target_scene, pools: List[List[Any]], limit: int = 1
    ) -> List[str]:
        """Find a canonical image from the same location_group.

        Used so 春香酒楼 / 春香酒楼前 / 后院 share the same building
        architecture, signage and palette instead of being generated
        independently."""
        group = (getattr(target_scene, "location_group", "") or "").strip().casefold()
        if not group:
            return []
        candidates = []
        for pool in pools:
            for scene in pool or []:
                if getattr(scene, "id", None) == getattr(target_scene, "id", None):
                    continue
                scene_group = (
                    (getattr(scene, "location_group", "") or "").strip().casefold()
                )
                if scene_group != group:
                    continue
                url = self._asset_primary_image_url(scene, "scene")
                if not url:
                    continue
                is_base = (getattr(scene, "name", "") or "").strip().casefold() == group
                candidates.append(
                    (1 if is_base else 0, getattr(scene, "visual_weight", 3) or 3, url)
                )
        candidates.sort(key=lambda item: (-item[0], -item[1]))
        paths = []
        for _, _, url in candidates[:limit]:
            path = self._localize_style_reference(url)
            if path:
                paths.append(path)
        return paths

    def collect_style_reference_paths(
        self,
        pools: List[List[Any]],
        asset_type: str,
        exclude_id: Optional[str] = None,
        limit: int = 4,
        target: Optional[Any] = None,
    ) -> List[str]:
        """Collect local reference images from existing same-type assets.

        Used to keep newly generated characters/scenes/props visually close to
        the already-imported/generated art (same series first, then global).
        """
        candidates: List[Any] = []
        for pool in pools:
            for asset in pool or []:
                if getattr(asset, "id", None) == exclude_id:
                    continue
                candidates.append(asset)
        if asset_type == "characters" or asset_type == "character":
            if target is not None:
                candidates = self._filter_style_ref_candidates(candidates, target)
        urls: List[str] = []
        for asset in candidates:
            u = self._asset_primary_image_url(asset, asset_type)
            if u and u not in urls:
                urls.append(u)
            if len(urls) >= limit:
                break
        paths: List[str] = []
        for u in urls:
            p = self._localize_style_reference(u)
            if p:
                paths.append(p)
        return paths

    def generate_asset(
        self,
        script_id: str,
        asset_id: str,
        asset_type: str,
        style_preset: str = None,
        reference_image_url: str = None,
        style_prompt: str = None,
        generation_type: str = "all",
        prompt: str = None,
        apply_style: bool = True,
        negative_prompt: str = None,
        batch_size: int = 1,
        model_name: str = None,
        aspect_ratio: str = None,
    ) -> Script:
        """Step 2: Generate a specific asset (character/scene/prop).
        If style_preset is None, uses the project's global style."""
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        # Get effective model names from project settings if not overridden
        t2i_model = model_name or script.model_settings.t2i_model
        i2i_model = script.model_settings.i2i_model

        # Get effective size based on asset type (aspect_ratio param overrides model_settings)
        from .assets import ASPECT_RATIO_TO_SIZE

        if aspect_ratio:
            effective_aspect = aspect_ratio
        elif asset_type == "character":
            effective_aspect = script.model_settings.character_aspect_ratio
        elif asset_type == "scene":
            effective_aspect = script.model_settings.scene_aspect_ratio
        elif asset_type == "prop":
            effective_aspect = script.model_settings.prop_aspect_ratio
        else:
            effective_aspect = "9:16"

        if asset_type == "character":
            default_size = "576*1024"
        elif asset_type == "scene":
            default_size = "1024*576"
        else:
            default_size = "1024*1024"

        effective_size = ASPECT_RATIO_TO_SIZE.get(effective_aspect, default_size)

        # Determine effective style: Art Direction > passed style > legacy style
        effective_positive_prompt = ""
        effective_negative_prompt = negative_prompt or ""

        # Resolve art_direction: episode own > series inherited
        resolved_art_direction = script.art_direction
        if not resolved_art_direction and script.series_id:
            series = self.series_store.get(script.series_id)
            if series and series.art_direction:
                resolved_art_direction = series.art_direction
        if isinstance(resolved_art_direction, dict):
            resolved_art_direction = ArtDirection(**resolved_art_direction)

        if apply_style:
            if resolved_art_direction and resolved_art_direction.style_config:
                effective_positive_prompt = resolved_art_direction.style_config.get(
                    "positive_prompt", ""
                )
                global_neg = resolved_art_direction.style_config.get(
                    "negative_prompt", ""
                )
                if global_neg:
                    effective_negative_prompt = (
                        f"{effective_negative_prompt}, {global_neg}"
                        if effective_negative_prompt
                        else global_neg
                    )
            elif style_prompt:
                effective_positive_prompt = style_prompt
            elif style_preset:
                effective_positive_prompt = f"{style_preset} style"
            elif script.style_preset:
                effective_positive_prompt = f"{script.style_preset} style"
                if script.style_prompt:
                    effective_positive_prompt += f", {script.style_prompt}"

        asset_list = []
        target_asset = None

        if asset_type == "character":
            asset_list = script.characters
        elif asset_type == "scene":
            asset_list = script.scenes
        elif asset_type == "prop":
            asset_list = script.props
        else:
            raise ValueError(f"Invalid asset_type: {asset_type}")

        target_asset = next((a for a in asset_list if a.id == asset_id), None)
        # Fallback: /projects/{id} returns merged characters (episode +
        # series + library, see get_project), so the frontend can pass a
        # series-level asset id for an episode-scoped request. Look it up
        # on the parent series if not on the episode itself.
        asset_is_series_level = False
        if not target_asset and script.series_id:
            series = self.series_store.get(script.series_id)
            if series:
                series_list = (
                    series.characters
                    if asset_type == "character"
                    else series.scenes
                    if asset_type == "scene"
                    else series.props
                )
                target_asset = next((a for a in series_list if a.id == asset_id), None)
                if target_asset:
                    asset_is_series_level = True
        if not target_asset:
            raise ValueError(f"{asset_type.capitalize()} {asset_id} not found")
        if getattr(target_asset, "locked", False):
            raise ValueError(
                f"{asset_type.capitalize()} {asset_id} is locked; unlock it before generating"
            )

        target_asset.status = GenerationStatus.PROCESSING
        self._save_data()
        if asset_is_series_level:
            self._save_series_data()

        series_obj = (
            self.series_store.get(script.series_id) if script.series_id else None
        )
        if asset_type == "character":
            style_pools = [
                script.characters,
                getattr(series_obj, "characters", []) or [],
                list(self.library_store.characters),
            ]
        elif asset_type == "scene":
            style_pools = [
                script.scenes,
                getattr(series_obj, "scenes", []) or [],
                list(self.library_store.scenes),
            ]
        else:
            style_pools = [
                script.props,
                getattr(series_obj, "props", []) or [],
                list(self.library_store.props),
            ]
        style_refs = self.collect_style_reference_paths(
            style_pools, asset_type, exclude_id=target_asset.id, target=target_asset
        )
        # IP-Adapter copies composition from the reference. For local R2V
        # reference sheets we need a full-body frame, so don't let a bust
        # reference override the framing; style comes from the 3D prompt.
        try:
            from ...models.local import local_enabled

            if local_enabled("image") and (
                asset_type in ("scene", "prop")
                or (asset_type == "character" and generation_type == "reference_sheet")
            ):
                style_refs = []
        except Exception:
            pass
        if style_refs:
            style_hint = (
                "consistent art style with the provided reference images, "
                "matching rendering, color grading, lighting and detail level"
            )
            effective_positive_prompt = (
                f"{effective_positive_prompt}, {style_hint}"
                if effective_positive_prompt
                else style_hint
            )
            logger.info(
                "Using %d style reference image(s) for %s %s",
                len(style_refs),
                asset_type,
                asset_id,
            )

        location_refs = []
        if asset_type == "scene":
            location_refs = self.collect_location_reference_paths(
                target_asset,
                [
                    script.scenes,
                    getattr(series_obj, "scenes", []) or [],
                    list(self.library_store.scenes),
                ],
            )
            if location_refs:
                effective_positive_prompt = (
                    f"{effective_positive_prompt}, same building and location as "
                    "the reference image, different camera view, consistent "
                    "architecture, signage and colors"
                    if effective_positive_prompt
                    else "same building and location as the reference image, "
                    "different camera view, consistent architecture, signage and colors"
                )
                effective_negative_prompt = (
                    f"{effective_negative_prompt}, different building, "
                    "mismatched architecture, different signage"
                    if effective_negative_prompt
                    else "different building, mismatched architecture, different signage"
                )
                logger.info(
                    "Using %d location reference image(s) for scene %s",
                    len(location_refs),
                    asset_id,
                )

        world_anchors = self._world_bible_asset_anchors(series_obj)
        if world_anchors:
            effective_positive_prompt = (
                f"{effective_positive_prompt}, {world_anchors}"
                if effective_positive_prompt
                else world_anchors
            )
        world_bible = getattr(series_obj, "world_bible", None) if series_obj else None
        if isinstance(world_bible, dict):
            neg_anchors = world_bible.get("negative_anchors")
            if isinstance(neg_anchors, (list, tuple)):
                neg_anchors = ", ".join(str(v) for v in neg_anchors[:12] if v)
            if neg_anchors:
                effective_negative_prompt = (
                    f"{effective_negative_prompt}, {neg_anchors}"
                    if effective_negative_prompt
                    else str(neg_anchors)
                )

        try:
            # Generate with Art Direction style injected
            if asset_type == "character":
                # Pass generation_type and specific prompt if available
                # If prompt is provided (from Workbench), use it directly.
                # Otherwise, asset_generator will construct it using effective_positive_prompt.
                # Note: If prompt is provided, we might still want to append style if it's not included?
                # For now, let's assume the Workbench passes the FULL prompt or we pass style separately.
                # The asset_generator.generate_character expects 'prompt' as the specific prompt.
                # If 'prompt' is None, it constructs one.
                # We should pass effective_positive_prompt as 'positive_prompt' (style suffix) to be appended if needed.
                self.asset_generator.generate_character(
                    target_asset,
                    generation_type=generation_type,
                    prompt=prompt,
                    positive_prompt=effective_positive_prompt,  # Used as style suffix if prompt is auto-generated
                    negative_prompt=effective_negative_prompt,
                    batch_size=batch_size,
                    model_name=t2i_model,
                    i2i_model_name=i2i_model,
                    size=effective_size,
                    reference_image_paths=style_refs,
                )
            elif asset_type == "scene":
                self.asset_generator.generate_scene(
                    target_asset,
                    effective_positive_prompt,
                    effective_negative_prompt,
                    batch_size=batch_size,
                    model_name=t2i_model,
                    size=effective_size,
                    reference_image_paths=style_refs,
                    location_reference_paths=location_refs,
                )
            elif asset_type == "prop":
                self.asset_generator.generate_prop(
                    target_asset,
                    effective_positive_prompt,
                    effective_negative_prompt,
                    batch_size=batch_size,
                    model_name=t2i_model,
                    size=effective_size,
                    reference_image_paths=style_refs,
                )

            target_asset.status = GenerationStatus.COMPLETED
        except Exception as e:
            target_asset.status = GenerationStatus.FAILED
            raise e
        finally:
            self._save_data()
            # If the asset lives on the parent series (not the episode),
            # _save_data() (which persists scripts/episodes) won't capture
            # the variant changes — persist the series too, otherwise the
            # generated image disappears on the next reload.
            if asset_is_series_level:
                self._save_series_data()

        return script

    def create_asset_generation_task(
        self,
        script_id: str,
        asset_id: str,
        asset_type: str,
        style_preset: str = None,
        reference_image_url: str = None,
        style_prompt: str = None,
        generation_type: str = "all",
        prompt: str = None,
        apply_style: bool = True,
        negative_prompt: str = None,
        batch_size: int = 1,
        model_name: str = None,
        aspect_ratio: str = None,
    ) -> Tuple[Script, str]:
        """Creates an async asset generation task and returns (script, task_id) immediately."""
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        # Find the asset and set to PROCESSING
        asset_list = []
        if asset_type == "character":
            asset_list = script.characters
        elif asset_type == "scene":
            asset_list = script.scenes
        elif asset_type == "prop":
            asset_list = script.props
        else:
            raise ValueError(f"Invalid asset_type: {asset_type}")

        target_asset = next((a for a in asset_list if a.id == asset_id), None)
        # Fallback to parent series for series-level assets (see generate_asset
        # for rationale — /projects returns merged characters).
        asset_is_series_level = False
        if not target_asset and script.series_id:
            series = self.series_store.get(script.series_id)
            if series:
                series_list = (
                    series.characters
                    if asset_type == "character"
                    else series.scenes
                    if asset_type == "scene"
                    else series.props
                )
                target_asset = next((a for a in series_list if a.id == asset_id), None)
                if target_asset:
                    asset_is_series_level = True
        if not target_asset:
            raise ValueError(f"{asset_type.capitalize()} {asset_id} not found")
        if getattr(target_asset, "locked", False):
            raise ValueError(
                f"{asset_type.capitalize()} {asset_id} is locked; unlock it before generating"
            )

        target_asset.status = GenerationStatus.PROCESSING
        if asset_is_series_level:
            self._save_series_data()

        # Create task
        task_id = str(uuid.uuid4())
        self.asset_generation_tasks[task_id] = {
            "status": "pending",  # pending -> processing -> completed/failed
            "progress": 0,
            "error": None,
            "script_id": script_id,
            "asset_id": asset_id,
            "asset_type": asset_type,
            "created_at": time.time(),
            # Store all params for later processing
            "params": {
                "style_preset": style_preset,
                "reference_image_url": reference_image_url,
                "style_prompt": style_prompt,
                "generation_type": generation_type,
                "prompt": prompt,
                "apply_style": apply_style,
                "negative_prompt": negative_prompt,
                "batch_size": batch_size,
                "model_name": model_name,
                "aspect_ratio": aspect_ratio,
            },
        }

        self._save_data()
        return script, task_id

    def process_asset_generation_task(self, task_id: str):
        """Processes an asset generation task in the background."""
        task = self.asset_generation_tasks.get(task_id)
        if not task:
            logger.error(f"Task {task_id} not found")
            return

        asset_type = task.get("asset_type", "asset")
        title = f"资产生成 · {asset_type}"
        series_id = None
        project_id = None
        if task.get("is_series"):
            series = self.series_store.get(task.get("script_id"))
            series_id = task.get("script_id")
            if series:
                title = f"系列资产生成 · {series.title} · {asset_type}"
        else:
            project_id = task.get("script_id")
            script = self.scripts.get(project_id)
            if script:
                title = f"资产生成 · {script.title} · {asset_type}"

        self.task_manager.register(
            task_id,
            kind="asset_generation",
            title=title,
            project_id=None if task.get("is_series") else project_id,
            series_id=series_id,
            asset_id=task.get("asset_id"),
            asset_type=asset_type,
        )

        task["status"] = "processing"

        try:
            self.task_manager.checkpoint(task_id)
            params = task["params"]
            if task.get("is_series"):
                # Series asset generation — operate on series_store
                self._process_series_asset_task(task, params)
            else:
                # Project asset generation — existing logic
                self.generate_asset(
                    task["script_id"],
                    task["asset_id"],
                    task["asset_type"],
                    params["style_preset"],
                    params["reference_image_url"],
                    params["style_prompt"],
                    params["generation_type"],
                    params["prompt"],
                    params["apply_style"],
                    params["negative_prompt"],
                    params["batch_size"],
                    params["model_name"],
                    params.get("aspect_ratio"),
                )
            self.task_manager.checkpoint(task_id)
            task["status"] = "completed"
            task["progress"] = 100
            self.task_manager.finish(task_id, "completed")
            logger.info(f"Task {task_id} completed successfully")
        except TaskStopped:
            task["status"] = "canceled"
            task["error"] = "Canceled by user"
            self.task_manager.finish(task_id, "canceled", error="Canceled by user")
            logger.info(f"Task {task_id} canceled by user")
        except Exception as e:
            task["status"] = "failed"
            task["error"] = str(e)
            self.task_manager.finish(task_id, "failed", error=str(e))
            logger.error(f"Task {task_id} failed: {e}")

    def _process_series_asset_task(self, task: Dict, params: Dict):
        """Process a Series asset generation task."""
        series_id = task["script_id"]  # stored as script_id for compatibility
        series = self.series_store.get(series_id)
        if not series:
            raise ValueError("Series not found")

        asset_id = task["asset_id"]
        asset_type = task["asset_type"]
        positive_prompt = params.get("effective_positive_prompt", "")
        negative_prompt = params.get("effective_negative_prompt", "")
        t2i_model = params.get("t2i_model", "wan2.6-t2i")
        effective_size = params.get("effective_size", "576*1024")
        batch_size = params.get("batch_size", 1)
        generation_type = params.get("generation_type", "all")
        prompt = params.get("prompt")
        reference_image_url = params.get("reference_image_url")

        if asset_type == "character":
            style_target = next(
                (c for c in series.characters if c.id == asset_id), None
            )
            style_pools = [series.characters, list(self.library_store.characters)]
        elif asset_type == "scene":
            style_target = next((s for s in series.scenes if s.id == asset_id), None)
            style_pools = [series.scenes, list(self.library_store.scenes)]
        else:
            style_target = next((p for p in series.props if p.id == asset_id), None)
            style_pools = [series.props, list(self.library_store.props)]
        style_refs = self.collect_style_reference_paths(
            style_pools, asset_type, exclude_id=asset_id, target=style_target
        )
        try:
            from ...models.local import local_enabled

            if local_enabled("image") and (
                asset_type in ("scene", "prop")
                or (asset_type == "character" and generation_type == "reference_sheet")
            ):
                style_refs = []
        except Exception:
            pass
        if style_refs:
            positive_prompt = (
                f"{positive_prompt}, consistent art style with the provided reference images, "
                "matching rendering, color grading, lighting and detail level"
                if positive_prompt
                else "consistent art style with the provided reference images, "
                "matching rendering, color grading, lighting and detail level"
            )

        location_refs = []
        if asset_type == "scene" and style_target is not None:
            location_refs = self.collect_location_reference_paths(
                style_target, [series.scenes, list(self.library_store.scenes)]
            )
            if location_refs:
                positive_prompt = (
                    f"{positive_prompt}, same building and location as the "
                    "reference image, different camera view, consistent "
                    "architecture, signage and colors"
                    if positive_prompt
                    else "same building and location as the reference image, "
                    "different camera view, consistent architecture, signage and colors"
                )
                negative_prompt = (
                    f"{negative_prompt}, different building, mismatched "
                    "architecture, different signage"
                    if negative_prompt
                    else "different building, mismatched architecture, different signage"
                )

        world_anchors = self._world_bible_asset_anchors(series)
        if world_anchors:
            positive_prompt = (
                f"{positive_prompt}, {world_anchors}"
                if positive_prompt
                else world_anchors
            )
        world_bible = getattr(series, "world_bible", None)
        if isinstance(world_bible, dict):
            neg_anchors = world_bible.get("negative_anchors")
            if isinstance(neg_anchors, (list, tuple)):
                neg_anchors = ", ".join(str(v) for v in neg_anchors[:12] if v)
            if neg_anchors:
                negative_prompt = (
                    f"{negative_prompt}, {neg_anchors}"
                    if negative_prompt
                    else str(neg_anchors)
                )

        if asset_type == "character":
            target = next((c for c in series.characters if c.id == asset_id), None)
            if not target:
                raise ValueError(f"Character {asset_id} not found in series")
            self.asset_generator.generate_character(
                target,
                generation_type=generation_type,
                prompt=prompt or "",
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                batch_size=batch_size,
                model_name=t2i_model,
                size=effective_size,
                reference_image_paths=style_refs,
            )
        elif asset_type == "scene":
            target = next((s for s in series.scenes if s.id == asset_id), None)
            if not target:
                raise ValueError(f"Scene {asset_id} not found in series")
            self.asset_generator.generate_scene(
                target,
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                batch_size=batch_size,
                model_name=t2i_model,
                size=effective_size,
                reference_image_paths=style_refs,
                location_reference_paths=location_refs,
            )
        elif asset_type == "prop":
            target = next((p for p in series.props if p.id == asset_id), None)
            if not target:
                raise ValueError(f"Prop {asset_id} not found in series")
            self.asset_generator.generate_prop(
                target,
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                batch_size=batch_size,
                model_name=t2i_model,
                size=effective_size,
                reference_image_paths=style_refs,
            )
        else:
            raise ValueError(f"Unknown asset type: {asset_type}")

        self._save_series_data()

    def get_asset_generation_task_status(
        self, task_id: str
    ) -> Optional[Dict[str, Any]]:
        """Returns the status of an asset generation task."""
        # Check image tasks first
        task = self.asset_generation_tasks.get(task_id)
        if not task:
            # Then check video tasks
            task = self.video_generation_tasks.get(task_id)

        if not task:
            return None

        return {
            "task_id": task_id,
            "status": task["status"],
            "progress": task.get("progress", 0),
            "error": task.get("error"),
            "asset_id": task.get("asset_id"),
            "asset_type": task.get("asset_type"),
            "script_id": task.get("script_id"),
            "created_at": task.get("created_at"),
        }

    def create_motion_ref_task(
        self,
        script_id: str,
        asset_id: str,
        asset_type: str,
        prompt: Optional[str] = None,
        audio_url: Optional[str] = None,
        duration: int = 5,
        batch_size: int = 1,
    ) -> Tuple[Script, str]:
        """Creates an async motion reference generation task."""
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        task_id = str(uuid.uuid4())
        self.video_generation_tasks[task_id] = {
            "status": "pending",
            "progress": 0,
            "error": None,
            "script_id": script_id,
            "asset_id": asset_id,
            "asset_type": asset_type,
            "created_at": time.time(),
            "params": {
                "prompt": prompt,
                "audio_url": audio_url,
                "duration": duration,
                "batch_size": batch_size,
            },
        }

        self._save_data()
        return script, task_id

    def process_motion_ref_task(self, script_id: str, task_id: str):
        """Processes a video generation task in the background."""
        task = self.video_generation_tasks.get(task_id)
        if not task:
            logger.error(f"Video task {task_id} not found")
            return

        task["status"] = "processing"

        script = self.scripts.get(script_id)
        title = (
            f"动效参考生成 · {script.title} · {task.get('asset_type', 'asset')}"
            if script
            else f"动效参考生成 · {task.get('asset_type', 'asset')}"
        )
        self.task_manager.register(
            task_id,
            kind="motion_ref",
            title=title,
            project_id=script_id,
            asset_id=task.get("asset_id"),
            asset_type=task.get("asset_type"),
        )

        try:
            self.task_manager.checkpoint(task_id)
            params = task["params"]
            # Call the synchronous generate_motion_ref method
            self.generate_motion_ref(
                script_id=script_id,
                asset_id=task["asset_id"],
                asset_type=task["asset_type"],
                prompt=params["prompt"],
                audio_url=params["audio_url"],
                duration=params["duration"],
                batch_size=params["batch_size"],
            )
            self.task_manager.checkpoint(task_id)
            task["status"] = "completed"
            task["progress"] = 100
            self.task_manager.finish(task_id, "completed")
            logger.info(f"Video task {task_id} completed successfully")
        except TaskStopped:
            task["status"] = "canceled"
            task["error"] = "Canceled by user"
            self.task_manager.finish(task_id, "canceled", error="Canceled by user")
            logger.info(f"Video task {task_id} canceled by user")
        except Exception as e:
            task["status"] = "failed"
            task["error"] = str(e)
            self.task_manager.finish(task_id, "failed", error=str(e))
            logger.error(f"Video task {task_id} failed: {e}")

    def sync_descriptions_from_script_entities(self, script_id: str) -> Script:
        """
        Syncs entity descriptions from ScriptProcessor parsed entities.
        This clears saved prompts so the UI will regenerate them from the current description.

        Note: This only updates prompts, not generated images/videos.
        """
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        # Clear saved prompts for all characters so UI will regenerate from description
        for character in script.characters:
            character.full_body_prompt = None
            character.three_view_prompt = None
            character.headshot_prompt = None
            character.video_prompt = None

        # Scenes and props might also have prompts to clear (if applicable)
        for scene in script.scenes:
            if hasattr(scene, "prompt"):
                scene.prompt = None

        for prop in script.props:
            if hasattr(prop, "prompt"):
                prop.prompt = None

        self._save_data()
        logger.info(
            f"Descriptions synced for script {script_id}: cleared prompts for {len(script.characters)} characters, {len(script.scenes)} scenes, {len(script.props)} props"
        )
        return script

    def add_character(self, script_id: str, name: str, description: str) -> Script:
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        new_char = Character(
            id=f"char_{uuid.uuid4().hex[:8]}", name=name, description=description
        )
        script.characters.append(new_char)
        self._save_data()
        return script

    def delete_character(self, script_id: str, char_id: str) -> Script:
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        script.characters = [c for c in script.characters if c.id != char_id]
        self._save_data()
        return script

    def add_scene(self, script_id: str, name: str, description: str) -> Script:
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        new_scene = Scene(
            id=f"scene_{uuid.uuid4().hex[:8]}", name=name, description=description
        )
        script.scenes.append(new_scene)
        self._save_data()
        return script

    def delete_scene(self, script_id: str, scene_id: str) -> Script:
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        script.scenes = [s for s in script.scenes if s.id != scene_id]
        self._save_data()
        return script

    def _find_asset_with_source(
        self, script: "Script", asset_id: str, asset_type: str
    ) -> Tuple[Optional[object], Optional[str]]:
        """Locate an asset by (id, type) in either the episode's local
        list OR the parent series' shared pool. Returns
        (asset, source) where source ∈ {"script", "series", "global"} so the
        caller can mutate the right object and save the right side.

        Episode-local always wins (the user explicitly forked this
        asset to override the series version). Falls back to series
        only when the id isn't local. Returns (None, None) when the
        asset doesn't exist in either container — caller should 404.
        """
        if asset_type == "character":
            ep_list = script.characters
        elif asset_type == "scene":
            ep_list = script.scenes
        elif asset_type == "prop":
            ep_list = script.props
        else:
            return None, None
        local = next((a for a in ep_list if a.id == asset_id), None)
        if local is not None:
            return local, "script"
        # Fall back to series shared pool if this episode belongs to
        # a series.
        if script.series_id:
            series = self.series_store.get(script.series_id)
            if series:
                if asset_type == "character":
                    sh_list = series.characters
                elif asset_type == "scene":
                    sh_list = series.scenes
                else:  # prop
                    sh_list = series.props
                shared = next((a for a in sh_list if a.id == asset_id), None)
                if shared is not None:
                    return shared, "series"
            # Series miss → fall through to the global library below.
        # Fall back to the project-independent global asset library
        # (lowest layer). Empty by default, so this is a no-op until
        # the global pool is populated.
        if asset_type == "character":
            gl_list = self.library_store.characters
        elif asset_type == "scene":
            gl_list = self.library_store.scenes
        else:  # prop
            gl_list = self.library_store.props
        glob = next((a for a in gl_list if a.id == asset_id), None)
        if glob is not None:
            return glob, "global"
        return None, None

    def _save_after_asset_mutation(self, source: str) -> None:
        """Persist after mutating an asset; pick the right save path
        based on which container the asset lives in (episode vs series
        vs global library)."""
        if source == "series":
            self._save_series_data()
        elif source == "global":
            self._save_library_data()
        else:
            self._save_data()

    def toggle_asset_lock(
        self, script_id: str, asset_id: str, asset_type: str
    ) -> Script:
        """Toggle the locked status of an asset. Works on both
        episode-local and series-shared assets (A2 decision: default
        write to series, since locking a shared character should
        affect all episodes that use it)."""
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        target_asset, source = self._find_asset_with_source(
            script, asset_id, asset_type
        )
        if not target_asset:
            raise ValueError(f"Asset {asset_id} of type {asset_type} not found")

        # Toggle the locked status
        target_asset.locked = not target_asset.locked
        self._save_after_asset_mutation(source)
        return script

    def toggle_asset_starred(
        self, script_id: str, asset_id: str, asset_type: str
    ) -> Script:
        """Toggle the starred (asset-library shortlist) status of an asset.
        Mirrors toggle_asset_lock — works on both episode-local and
        series-shared assets via _find_asset_with_source."""
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        target_asset, source = self._find_asset_with_source(
            script, asset_id, asset_type
        )
        if not target_asset:
            raise ValueError(f"Asset {asset_id} of type {asset_type} not found")

        target_asset.starred = not target_asset.starred
        self._save_after_asset_mutation(source)
        return script

    def toggle_project_starred(self, script_id: str) -> Script:
        """Toggle the user-starred (featured shortlist) flag on a project.
        Starred projects get the amber-halation 'featured' treatment in the
        gallery. Mirrors toggle_asset_starred but at the Script level. The
        read-modify-write is wrapped in _save_lock so the toggle is atomic."""
        with self._save_lock:
            script = self.scripts.get(script_id)
            if not script:
                raise ValueError("Script not found")
            script.starred = not script.starred
            self._save_data()
            return script

    def toggle_frame_lock(self, script_id: str, frame_id: str) -> Script:
        """Toggle the locked status of a frame."""
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        target_frame = next((f for f in script.frames if f.id == frame_id), None)
        if not target_frame:
            raise ValueError(f"Frame {frame_id} not found")

        # Toggle the locked status
        target_frame.locked = not target_frame.locked
        self._save_data()
        return script

    def update_asset_image(
        self, script_id: str, asset_id: str, asset_type: str, image_url: str
    ) -> Script:
        """Updates the image URL of an asset manually. Per A2 decision,
        series-shared assets are updated in place (shared semantics);
        episode-local assets are updated locally."""
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        target_asset, source = self._find_asset_with_source(
            script, asset_id, asset_type
        )
        if not target_asset:
            raise ValueError(f"Asset {asset_id} of type {asset_type} not found")

        target_asset.image_url = image_url
        # For characters, also update avatar if it's not set or if we want to sync them
        # For now, let's assume the uploaded image is the main reference.
        # If it's a character, we might want to set avatar_url to the same image for simplicity
        if asset_type == "character":
            target_asset.avatar_url = image_url

        self._save_after_asset_mutation(source)
        return script

    def update_asset_description(
        self, script_id: str, asset_id: str, asset_type: str, description: str
    ) -> Script:
        """Updates the description of an asset."""
        return self.update_asset_attributes(
            script_id, asset_id, asset_type, {"description": description}
        )

    def update_asset_attributes(
        self, script_id: str, asset_id: str, asset_type: str, attributes: Dict[str, Any]
    ) -> Script:
        """Updates arbitrary attributes of an asset. Routes the write
        to either the episode-local or the parent series' shared copy
        depending on which container owns the asset (A2 decision)."""
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        target_asset, source = self._find_asset_with_source(
            script, asset_id, asset_type
        )
        if not target_asset:
            raise ValueError(f"Asset {asset_id} of type {asset_type} not found")

        # Update attributes
        for key, value in attributes.items():
            if hasattr(target_asset, key):
                setattr(target_asset, key, value)
            else:
                logger.warning(f"Attribute {key} not found in {asset_type} model")

        self._save_after_asset_mutation(source)
        return script

    def add_uploaded_asset_variant(
        self,
        script_id: str,
        asset_type: str,
        asset_id: str,
        upload_type: str,
        image_url: str,
        description: Optional[str] = None,
    ) -> Script:
        """
        Adds an uploaded image as a new variant to an asset.
        The uploaded image is marked with is_uploaded_source=True.

        Args:
            script_id: The project ID
            asset_type: "character", "scene", or "prop"
            asset_id: The asset ID
            upload_type: "full_body", "head_shot", "three_views", or "image"
            image_url: URL of the uploaded image (OSS Object Key)
            description: Optional modified description for reverse generation
        """
        from .models import ImageVariant, AssetUnit

        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        # Find target asset
        target_asset = None
        if asset_type == "character":
            target_asset = next(
                (c for c in script.characters if c.id == asset_id), None
            )
        elif asset_type == "scene":
            target_asset = next((s for s in script.scenes if s.id == asset_id), None)
        elif asset_type == "prop":
            target_asset = next((p for p in script.props if p.id == asset_id), None)

        if not target_asset:
            raise ValueError(f"Asset {asset_id} of type {asset_type} not found")

        # Create new variant with upload source flag
        new_variant = ImageVariant(
            id=str(uuid.uuid4()),
            url=image_url,
            prompt_used=description or target_asset.description,
            is_uploaded_source=True,
            upload_type=upload_type,
        )

        # Update description if provided
        if description:
            target_asset.description = description

        # Add variant to the appropriate asset unit
        if asset_type == "character":
            # Map upload_type to the correct asset unit
            if upload_type == "full_body":
                target_unit = target_asset.full_body
            elif upload_type == "head_shot":
                target_unit = target_asset.head_shot
            elif upload_type == "three_views":
                target_unit = target_asset.three_views
            else:
                raise ValueError(f"Invalid upload_type for character: {upload_type}")

            # Ensure AssetUnit exists
            if target_unit is None:
                target_unit = AssetUnit()
                if upload_type == "full_body":
                    target_asset.full_body = target_unit
                elif upload_type == "head_shot":
                    target_asset.head_shot = target_unit
                elif upload_type == "three_views":
                    target_asset.three_views = target_unit

            # Add variant and select it
            target_unit.image_variants.append(new_variant)
            target_unit.selected_image_id = new_variant.id
            target_unit.image_updated_at = time.time()

            # === ALSO UPDATE LEGACY FIELDS for frontend compatibility ===
            # Create variant for legacy ImageAsset structure
            legacy_variant = ImageVariant(
                id=new_variant.id,
                url=image_url,
                prompt_used=description or target_asset.description,
                is_uploaded_source=True,
                upload_type=upload_type,
            )

            if upload_type == "full_body":
                # Ensure full_body_asset exists
                if target_asset.full_body_asset is None:
                    from .models import ImageAsset

                    target_asset.full_body_asset = ImageAsset()
                target_asset.full_body_asset.variants.append(legacy_variant)
                target_asset.full_body_asset.selected_id = new_variant.id
                target_asset.full_body_image_url = image_url
            elif upload_type == "head_shot":
                # Ensure headshot_asset exists
                if target_asset.headshot_asset is None:
                    from .models import ImageAsset

                    target_asset.headshot_asset = ImageAsset()
                target_asset.headshot_asset.variants.append(legacy_variant)
                target_asset.headshot_asset.selected_id = new_variant.id
                target_asset.headshot_image_url = image_url
            elif upload_type == "three_views":
                # Ensure three_view_asset exists
                if target_asset.three_view_asset is None:
                    from .models import ImageAsset

                    target_asset.three_view_asset = ImageAsset()
                target_asset.three_view_asset.variants.append(legacy_variant)
                target_asset.three_view_asset.selected_id = new_variant.id
                target_asset.three_view_image_url = image_url

            logger.info(
                f"Added uploaded variant {new_variant.id} to character {asset_id} {upload_type}"
            )

        elif asset_type in ["scene", "prop"]:
            # Scene and Prop have a single 'image' asset unit
            if not hasattr(target_asset, "image") or target_asset.image is None:
                target_asset.image = AssetUnit()

            target_asset.image.image_variants.append(new_variant)
            target_asset.image.selected_image_id = new_variant.id
            target_asset.image.image_updated_at = time.time()

            # Also update legacy image_url field
            target_asset.image_url = image_url

            logger.info(
                f"Added uploaded variant {new_variant.id} to {asset_type} {asset_id}"
            )

        self._save_data()
        return script

    def update_project_style(
        self, script_id: str, style_preset: str, style_prompt: Optional[str] = None
    ) -> Script:
        """Updates the global style settings for a project."""
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        script.style_preset = style_preset
        script.style_prompt = style_prompt
        script.updated_at = time.time()
        self._save_data()
        return script

    def save_art_direction(
        self,
        script_id: str,
        selected_style_id: str,
        style_config: Dict[str, Any],
        custom_styles: List[Dict[str, Any]] = None,
        ai_recommendations: List[Dict[str, Any]] = None,
    ) -> Script:
        """Saves the Art Direction configuration."""
        from .models import ArtDirection

        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        # Create Art Direction object
        art_direction = ArtDirection(
            selected_style_id=selected_style_id,
            style_config=style_config,
            custom_styles=custom_styles or [],
            ai_recommendations=ai_recommendations or [],
        )

        script.art_direction = art_direction
        script.updated_at = time.time()
        self._save_data()
        return script

    # === STORYBOARD DRAMATIZATION v2 ===

    def analyze_text_to_frames(self, script_id: str, text: str) -> Script:
        """
        Analyzes script text and generates storyboard frames using LLM.
        Replaces existing frames with newly generated ones.
        """
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        logger.info(f"Analyzing text to frames for project {script_id}")

        # Resolve assets (merge Series + Episode if applicable)
        resolved = self.resolve_episode_assets(script)
        all_characters = resolved["characters"]
        all_scenes = resolved["scenes"]
        all_props = resolved["props"]

        # Build entities JSON from resolved characters, scenes, props
        entities_json = {
            "characters": [
                {"id": c.id, "name": c.name, "description": c.description}
                for c in all_characters
            ],
            "scenes": [
                {"id": s.id, "name": s.name, "description": s.description}
                for s in all_scenes
            ],
            "props": [
                {"id": p.id, "name": p.name, "description": p.description}
                for p in all_props
            ],
        }

        # Resolve effective storyboard-extraction prompt (Episode → Series → built-in default).
        series = (
            self.get_series(script.series_id)
            if getattr(script, "series_id", None)
            else None
        )
        storyboard_extraction_prompt = self.get_effective_prompt(
            "storyboard_extraction", script, series
        )
        world_context = self._world_bible_context(series)
        previous_context = self._previous_episode_context(script)

        # Convert raw novel prose into screenplay format first (novel -> screenplay),
        # otherwise the storyboard extractor returns an empty frames array.
        analysis_text = text
        try:
            looks_like_screenplay = ("△" in text) or ("人物：" in text)
            if not looks_like_screenplay:
                converted = self.script_processor.novel_to_screenplay(
                    text, entities_json
                )
                if converted and converted.strip():
                    analysis_text = converted
                    logger.info(
                        "Converted novel to screenplay: %d chars", len(converted)
                    )
        except Exception as exc:
            logger.warning("novel_to_screenplay failed: %s", exc)

        # Call LLM to analyze text (may raise RuntimeError on parse failure)
        raw_frames = self.script_processor.analyze_to_storyboard(
            analysis_text,
            entities_json,
            custom_extraction_prompt=storyboard_extraction_prompt,
            world_context=world_context,
            previous_context=previous_context,
        )

        if not raw_frames:
            raise RuntimeError("AI 分镜分析未返回任何帧数据，请重试。")

        # Verbatim coverage: no source line may be dropped. Backfill missing blocks
        # by running the same extractor on just the missing lines.
        try:
            from .verbatim_check import extract_blocks, missing_blocks

            blocks = extract_blocks(analysis_text)
            missing = missing_blocks(analysis_text, raw_frames)
            missing_ratio = len(missing) / max(1, len(blocks))
            if missing and missing_ratio <= 0.5:
                logger.warning(
                    "Verbatim coverage: %d source blocks missing (%.0f%%); backfilling",
                    len(missing),
                    missing_ratio * 100,
                )
                extra = self.script_processor.analyze_to_storyboard(
                    "\n".join(missing),
                    entities_json,
                    custom_extraction_prompt=storyboard_extraction_prompt,
                    world_context=world_context,
                    previous_context=previous_context,
                )
                if extra:

                    def _frame_key(frame: Dict[str, Any]) -> str:
                        return "".join(
                            str(
                                (frame.get("action_summary") or "")
                                + (frame.get("dialogue") or "")
                                + (frame.get("action_description") or "")
                            ).split()
                        )

                    seen = {_frame_key(f) for f in raw_frames}
                    max_extra = min(len(missing), max(10, len(raw_frames) // 2))
                    unique_extra = []
                    for frame in extra:
                        key = _frame_key(frame)
                        if key and key in seen:
                            continue
                        seen.add(key)
                        unique_extra.append(frame)
                        if len(unique_extra) >= max_extra:
                            break
                    raw_frames.extend(unique_extra)
                    logger.info(
                        "Verbatim backfill added %d unique frames (of %d returned)",
                        len(unique_extra),
                        len(extra),
                    )
            elif missing:
                logger.warning(
                    "Coverage detector reports %.0f%% blocks missing — likely a "
                    "matching false-positive; skipping backfill to avoid duplicate "
                    "frames and runaway LLM calls.",
                    missing_ratio * 100,
                )
        except Exception as exc:
            logger.warning("verbatim coverage check failed: %s", exc)

        # Convert raw frame dicts to StoryboardFrame objects
        new_frames = []
        for idx, frame_data in enumerate(raw_frames):
            # Resolve scene ID by name
            scene_ref_name = frame_data.get("scene_ref_name", "")
            scene_id = None
            for scene in all_scenes:
                if scene.name == scene_ref_name or scene_ref_name in scene.name:
                    scene_id = scene.id
                    break
            if not scene_id and all_scenes:
                scene_id = all_scenes[0].id  # Fallback to first scene
            elif not scene_id:
                scene_id = str(uuid.uuid4())  # Generate a placeholder ID

            # Resolve character IDs by names (case-insensitive, bidirectional contains)
            char_ref_names = frame_data.get("character_ref_names", [])
            character_ids = []
            for char_name in char_ref_names:
                cn = char_name.strip().lower()
                for char in all_characters:
                    cname = char.name.strip().lower()
                    if cname == cn or cn in cname or cname in cn:
                        character_ids.append(char.id)
                        break

            # Resolve prop IDs by names (case-insensitive, bidirectional contains)
            prop_ref_names = frame_data.get("prop_ref_names", [])
            prop_ids = []
            for prop_name in prop_ref_names:
                pn = prop_name.strip().lower()
                for prop in all_props:
                    pname = prop.name.strip().lower()
                    if pname == pn or pn in pname or pname in pn:
                        prop_ids.append(prop.id)
                        break

            _raw_duration = frame_data.get("duration")
            _duration = None
            if _raw_duration is not None:
                try:
                    _duration = int(float(str(_raw_duration).strip().rstrip("sS")))
                except Exception:
                    _digits = "".join(ch for ch in str(_raw_duration) if ch.isdigit())
                    _duration = int(_digits) if _digits else None

            frame = StoryboardFrame(
                id=str(uuid.uuid4()),
                scene_id=scene_id,
                character_ids=character_ids,
                prop_ids=prop_ids,
                action_description=frame_data.get(
                    "action_summary", frame_data.get("action_description", "")
                ),
                visual_atmosphere=frame_data.get("visual_atmosphere"),
                shot_size=frame_data.get("shot_size"),
                camera_angle=frame_data.get("camera_angle", "平视"),
                camera_movement=frame_data.get("camera_movement"),
                dialogue=frame_data.get("dialogue"),
                speaker=frame_data.get("speaker"),
                duration=_duration,
                status=GenerationStatus.PENDING,
            )
            new_frames.append(frame)

        # Mark asset names for their first appearance. These are burned into
        # storyboard images and R2V videos as calligraphy name plates.
        seen_chars, seen_scenes, seen_props = set(), set(), set()
        for frame in new_frames:
            labels = []
            scene_obj = next((s for s in all_scenes if s.id == frame.scene_id), None)
            if frame.scene_id and frame.scene_id not in seen_scenes and scene_obj:
                labels.append({"type": "scene", "name": scene_obj.name})
                seen_scenes.add(frame.scene_id)
            for char_id in frame.character_ids:
                if char_id in seen_chars:
                    continue
                char_obj = next((c for c in all_characters if c.id == char_id), None)
                if char_obj:
                    labels.append({"type": "character", "name": char_obj.name})
                    seen_chars.add(char_id)
            for prop_id in frame.prop_ids:
                if prop_id in seen_props:
                    continue
                prop_obj = next((p for p in all_props if p.id == prop_id), None)
                if prop_obj:
                    labels.append({"type": "prop", "name": prop_obj.name})
                    seen_props.add(prop_id)
            frame.asset_labels = labels[:6]

        # Replace existing frames with new ones
        script.frames = new_frames
        script.updated_at = time.time()

        logger.info(f"Generated {len(new_frames)} frames from text analysis")
        self._save_data()
        return script

    def refine_frame(self, script_id: str, frame_id: str) -> Optional[StoryboardFrame]:
        """Phase 2: Refine a single coarse frame into a rich frame."""
        from .prompt_assembly import assemble_prompt, sync_dialogue_to_tts
        from .models import (
            DialogueStructured,
            CameraMovementData,
            Blocking,
            AudioNote,
            LightingData,
            StageSubject,
        )

        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        frame = next((f for f in script.frames if f.id == frame_id), None)
        if not frame:
            raise ValueError(f"Frame {frame_id} not found")

        frame_idx = script.frames.index(frame)
        resolved = self.resolve_episode_assets(script)
        all_characters = resolved["characters"]
        all_scenes = resolved["scenes"]

        # Build coarse frame dict for LLM
        coarse = {
            "action_summary": frame.action_description,
            "shot_size": frame.shot_size,
            "camera_angle": frame.camera_angle,
            "camera_movement": frame.camera_movement,
            "dialogue": frame.dialogue,
            "speaker": frame.speaker,
            "duration": frame.duration,
            "character_names": [
                c.name for c in all_characters if c.id in frame.character_ids
            ],
            "scene_name": next(
                (s.name for s in all_scenes if s.id == frame.scene_id), None
            ),
        }

        # Character/scene assets
        char_assets = [
            {"name": c.name, "description": c.description, "clothing": c.clothing or ""}
            for c in all_characters
            if c.id in frame.character_ids
        ]
        scene_assets = [
            {"name": s.name, "description": s.description}
            for s in all_scenes
            if s.id == frame.scene_id
        ]

        # Adjacent frame context
        prev_ctx = None
        if frame_idx > 0:
            pf = script.frames[frame_idx - 1]
            prev_ctx = f"Action: {pf.action_description}. Shot: {pf.shot_size}, {pf.camera_angle}."
        next_ctx = None
        if frame_idx < len(script.frames) - 1:
            nf = script.frames[frame_idx + 1]
            next_ctx = f"Action: {nf.action_description}. Shot: {nf.shot_size}, {nf.camera_angle}."

        result = self.script_processor.refine_frame_to_rich(
            coarse, char_assets, scene_assets, prev_ctx, next_ctx
        )
        if not result:
            return frame

        # Map result onto frame fields
        if result.get("visual_description"):
            from .prompt_assembly import inject_reference_tags

            frame.visual_description = inject_reference_tags(
                result["visual_description"], frame, all_characters, all_scenes
            )
        if result.get("shot_size"):
            frame.shot_size = result["shot_size"]
        if result.get("camera_angle"):
            frame.camera_angle = result["camera_angle"]
        if result.get("duration"):
            frame.duration = result["duration"]
        if result.get("transition_hint"):
            frame.transition_hint = result["transition_hint"]

        # Camera movement structured
        cm = result.get("camera_movement")
        if cm and isinstance(cm, dict) and cm.get("primary"):
            frame.camera_movement_structured = CameraMovementData(
                primary=cm["primary"],
                secondary=cm.get("secondary"),
                speed=cm.get("speed", "normal"),
                description=cm.get("description"),
            )

        # Blocking
        blk = result.get("blocking")
        if blk and isinstance(blk, dict) and blk.get("description"):
            stage_list = None
            if blk.get("stage") and isinstance(blk["stage"], list):
                stage_list = [
                    StageSubject(
                        ref=s.get("ref", ""),
                        zone=s.get("zone", "center"),
                        depth=s.get("depth", "mid"),
                        height=s.get("height"),
                        facing=s.get("facing"),
                        posture=s.get("posture"),
                    )
                    for s in blk["stage"]
                    if isinstance(s, dict)
                ]
            frame.blocking = Blocking(
                description=blk["description"],
                stage=stage_list,
                camera_relation=blk.get("camera_relation"),
            )

        # Dialogue structured
        ds = result.get("dialogue_structured")
        if ds and isinstance(ds, dict) and ds.get("line"):
            frame.dialogue_structured = DialogueStructured(
                speaker=ds.get("speaker", frame.speaker or ""),
                line=ds["line"],
                emotion=ds.get("emotion"),
                delivery=ds.get("delivery"),
            )

        # Audio note
        an = result.get("audio_note")
        if an and isinstance(an, dict) and (an.get("sfx") or an.get("ambience")):
            frame.audio_note = AudioNote(
                sfx=an.get("sfx"),
                ambience=an.get("ambience"),
                bgm_note=an.get("bgm_note"),
            )

        # Lighting
        lt = result.get("lighting")
        if (
            lt
            and isinstance(lt, dict)
            and (lt.get("description") or lt.get("direction"))
        ):
            frame.lighting = LightingData(
                direction=lt.get("direction"),
                quality=lt.get("quality"),
                color_temp=lt.get("color_temp"),
                description=lt.get("description"),
            )

        # Sync dialogue → TTS instructions & compute assembled prompt
        sync_dialogue_to_tts(frame)
        frame.assembled_prompt = assemble_prompt(frame, all_characters)
        frame.updated_at = time.time()

        self._save_data()
        return frame

    def refine_batch_generator(self, script_id: str):
        """Phase 2: Generator that yields SSE events while refining all frames."""
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        total = len(script.frames)
        success = 0
        failed = 0

        for idx, frame in enumerate(script.frames):
            yield (
                "frame_refine_start",
                {
                    "frame_id": frame.id,
                    "frame_index": idx,
                    "total": total,
                    "label": frame.action_description[:40]
                    if frame.action_description
                    else f"Frame {idx + 1}",
                },
            )
            try:
                self.refine_frame(script_id, frame.id)
                success += 1
                yield (
                    "frame_refine_complete",
                    {
                        "frame_id": frame.id,
                        "frame_index": idx,
                        "total": total,
                    },
                )
            except Exception as exc:
                failed += 1
                logger.error(f"[refine_batch] frame={frame.id} error={exc}")
                yield (
                    "frame_refine_error",
                    {
                        "frame_id": frame.id,
                        "frame_index": idx,
                        # Don't leak exception details to the client (CodeQL
                        # py/stack-trace-exposure); full error is in the log above.
                        "error": f"分镜优化失败（{type(exc).__name__}），详情请查看服务端日志",
                    },
                )

        yield ("batch_complete", {"total": total, "success": success, "failed": failed})

    def refine_frame_prompt(
        self,
        script_id: str,
        frame_id: str,
        raw_prompt: str,
        assets: List[Dict[str, Any]],
        feedback: str = "",
    ) -> Dict[str, Any]:
        """
        Refines a raw prompt into bilingual (CN/EN) prompts using LLM.
        Also updates the frame with the refined prompts.
        """
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        logger.debug(f"Refining prompt for frame {frame_id}")

        # Read custom prompt config with 3-level fallback (Episode → Series → default)
        series = self.series_store.get(script.series_id) if script.series_id else None
        custom_prompt = self.get_effective_prompt("storyboard_polish", script, series)
        # If it's the system default, pass empty so the LLM method uses its built-in default
        from .llm import DEFAULT_STORYBOARD_POLISH_PROMPT

        if custom_prompt == DEFAULT_STORYBOARD_POLISH_PROMPT:
            custom_prompt = ""

        # Call LLM to refine prompt
        result = self.script_processor.polish_storyboard_prompt(
            raw_prompt, assets, feedback, custom_prompt
        )

        # Find and update the frame
        frame_found = False
        for frame in script.frames:
            if frame.id == frame_id:
                frame.image_prompt_cn = result.get("prompt_cn")
                frame.image_prompt_en = result.get("prompt_en")
                frame.image_prompt = result.get("prompt_en")  # Also update legacy field
                frame.updated_at = time.time()
                frame_found = True
                break

        if frame_found:
            self._save_data()

        return {
            "prompt_cn": result.get("prompt_cn"),
            "prompt_en": result.get("prompt_en"),
            "frame_updated": frame_found,
        }

    def generate_storyboard(self, script_id: str) -> Script:
        """Step 3: Generate storyboard images (Initial/Batch)."""
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        resolved = self.resolve_episode_assets(script)
        script = self.storyboard_generator.generate_storyboard(
            script,
            characters=resolved["characters"],
            scenes=resolved["scenes"],
        )
        self._save_data()
        return script

    def update_frame(self, script_id: str, frame_id: str, **kwargs) -> Script:
        """Update frame data (prompt, scene_id, character_ids, etc.)."""
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        frame = next((f for f in script.frames if f.id == frame_id), None)
        if not frame:
            raise ValueError(f"Frame {frame_id} not found")

        # Update only provided fields
        if kwargs.get("image_prompt") is not None:
            frame.image_prompt = kwargs["image_prompt"]
        if kwargs.get("action_description") is not None:
            frame.action_description = kwargs["action_description"]
        if kwargs.get("dialogue") is not None:
            frame.dialogue = kwargs["dialogue"]
        if kwargs.get("camera_angle") is not None:
            frame.camera_angle = kwargs["camera_angle"]
        if kwargs.get("scene_id") is not None:
            frame.scene_id = kwargs["scene_id"]
        if kwargs.get("character_ids") is not None:
            frame.character_ids = kwargs["character_ids"]
        if kwargs.get("duration") is not None:
            frame.duration = kwargs["duration"]
        if kwargs.get("shot_size") is not None:
            frame.shot_size = kwargs["shot_size"]
        if kwargs.get("camera_movement_description") is not None:
            if frame.camera_movement_structured:
                frame.camera_movement_structured.description = kwargs[
                    "camera_movement_description"
                ]
                frame.camera_movement_structured.primary = kwargs[
                    "camera_movement_description"
                ]
            else:
                from .models import CameraMovementData

                frame.camera_movement_structured = CameraMovementData(
                    primary=kwargs["camera_movement_description"],
                    speed="normal",
                    description=kwargs["camera_movement_description"],
                )
        if kwargs.get("transition_hint") is not None:
            frame.transition_hint = kwargs["transition_hint"]

        self._save_data()
        return script

    def add_frame(
        self,
        script_id: str,
        scene_id: str = None,
        action_description: str = "",
        camera_angle: str = "medium_shot",
        insert_at: int = None,
    ) -> Script:
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        new_frame = StoryboardFrame(
            id=f"frame_{uuid.uuid4().hex[:8]}",
            scene_id=scene_id or (script.scenes[0].id if script.scenes else ""),
            character_ids=[],
            action_description=action_description,
            camera_angle=camera_angle,
        )

        if insert_at is not None and 0 <= insert_at <= len(script.frames):
            script.frames.insert(insert_at, new_frame)
        else:
            script.frames.append(new_frame)

        self._save_data()
        return script

    def copy_frame(
        self, script_id: str, frame_id: str, insert_at: int = None
    ) -> Script:
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        original_frame = next((f for f in script.frames if f.id == frame_id), None)
        if not original_frame:
            raise ValueError(f"Frame {frame_id} not found")

        # Create a deep copy with new ID
        new_frame = original_frame.copy()
        new_frame.id = f"frame_{uuid.uuid4().hex[:8]}"
        new_frame.updated_at = time.time()
        # Reset generation status and URLs for the copy?
        # Usually copy implies copying content, but maybe we want to keep the image?
        # Let's keep the image/content but reset status if it was processing?
        # Actually, if we copy, we probably want the same image reference initially.
        # But we should reset the "locked" status maybe?
        new_frame.locked = False

        if insert_at is not None and 0 <= insert_at <= len(script.frames):
            script.frames.insert(insert_at, new_frame)
        else:
            # Insert after the original frame by default
            try:
                original_index = script.frames.index(original_frame)
                script.frames.insert(original_index + 1, new_frame)
            except ValueError:
                script.frames.append(new_frame)

        self._save_data()
        return script

    def delete_frame(self, script_id: str, frame_id: str) -> Script:
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        script.frames = [f for f in script.frames if f.id != frame_id]
        self._save_data()
        return script

    def reorder_frames(self, script_id: str, frame_ids: List[str]) -> Script:
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        frame_map = {f.id: f for f in script.frames}
        new_frames = []
        for fid in frame_ids:
            if fid in frame_map:
                new_frames.append(frame_map[fid])

        script.frames = new_frames
        self._save_data()
        return script

    def generate_motion_ref(
        self,
        script_id: str,
        asset_id: str,
        asset_type: str,  # 'full_body' | 'head_shot' for characters; 'scene' | 'prop' for scenes and props
        prompt: Optional[str] = None,
        audio_url: Optional[str] = None,
        duration: int = 5,
        batch_size: int = 1,
    ) -> Script:
        """Generate Motion Reference video for an asset (Character Full Body/Headshot, Scene, or Prop).

        Args:
            script_id: ID of the project/script
            asset_id: ID of the asset (character, scene, or prop)
            asset_type: 'full_body' | 'head_shot' for characters; 'scene' or 'prop' for scenes and props
            prompt: Custom prompt for motion generation
            audio_url: URL of driving audio for lip-sync
            duration: Video duration in seconds (5 or 10)
            batch_size: Number of videos to generate
        """
        from .models import VideoVariant, AssetUnit, VideoTask

        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        # Find the target asset based on type
        target_asset = None
        asset_display_name = ""

        if asset_type in ["full_body", "head_shot"]:
            # Find the character
            target_asset = next(
                (c for c in script.characters if c.id == asset_id), None
            )
            asset_display_name = "Character"
        elif asset_type == "scene":
            # Find the scene
            target_asset = next((s for s in script.scenes if s.id == asset_id), None)
            asset_display_name = "Scene"
        elif asset_type == "prop":
            # Find the prop
            target_asset = next((p for p in script.props if p.id == asset_id), None)
            asset_display_name = "Prop"
        else:
            raise ValueError(
                f"Invalid asset_type: {asset_type}. Must be 'full_body', 'head_shot', 'scene', or 'prop'"
            )

        if not target_asset:
            raise ValueError(f"{asset_display_name} {asset_id} not found")

        # Get the appropriate AssetUnit or image URL based on the asset type
        asset_unit = None  # For characters with AssetUnit
        generated_videos = []  # Store generated videos

        if asset_type in ["full_body", "head_shot"]:
            # Handle character asset
            asset_unit = getattr(target_asset, asset_type, None)
            # Get source image from the AssetUnit or legacy field
            if asset_unit and asset_unit.selected_image_id:
                source_img = next(
                    (
                        v
                        for v in asset_unit.image_variants
                        if v.id == asset_unit.selected_image_id
                    ),
                    None,
                )
                source_image_url = (
                    source_img.url
                    if source_img
                    else (
                        target_asset.full_body_image_url
                        if asset_type == "full_body"
                        else target_asset.headshot_image_url
                    )
                )
            else:
                source_image_url = (
                    target_asset.full_body_image_url
                    if asset_type == "full_body"
                    else target_asset.headshot_image_url
                )

            # Default prompt for character
            if not prompt:
                if audio_url:
                    prompt = f"{asset_type.replace('_', ' ').title()} character reference video. {target_asset.description}. The character is speaking naturally matching the audio, with accurate lip-sync and facial expressions. Stable camera, high quality, 4k."
                else:
                    prompt = f"{asset_type.replace('_', ' ').title()} character reference video. {target_asset.description}. Looking around, breathing, slight movement, subtle gestures. Stable camera, high quality, 4k."
        else:
            # Handle scene or prop assets
            source_image_url = target_asset.image_url
            # Default prompt for scene and prop
            if not prompt:
                if asset_type == "scene":
                    if audio_url:
                        prompt = f"Cinematic scene video reference of {target_asset.name}. {target_asset.description}. Ambient motion, lighting changes, natural elements moving, birds, clouds. Soundscape matching the audio. High quality, 4k."
                    else:
                        prompt = f"Cinematic scene video reference of {target_asset.name}. {target_asset.description}. Ambient motion, lighting changes, natural elements moving, birds, clouds. Slow pan across the scene. High quality, 4k."
                else:  # prop
                    if audio_url:
                        prompt = f"Cinematic prop video reference of {target_asset.name}. {target_asset.description}. Rotating object, detailed textures visible, ambient motion, subtle movements matching audio. High quality, 4k."
                    else:
                        prompt = f"Cinematic prop video reference of {target_asset.name}. {target_asset.description}. Rotating object, detailed textures visible, ambient motion, subtle movements. High quality, 4k."

        # Check if source image exists
        if not source_image_url:
            raise ValueError(
                f"No source image available for {asset_type}. Please generate a static image first."
            )

        # Generate videos based on the asset type
        for i in range(batch_size):
            try:
                # Call video generator (I2V)
                video_result = self.video_generator.generate_i2v(
                    image_url=source_image_url,
                    prompt=prompt,
                    duration=duration,
                    audio_url=audio_url,
                )

                if video_result and video_result.get("video_url"):
                    if asset_type in ["full_body", "head_shot"]:
                        # For characters, create VideoVariant in AssetUnit
                        video_variant = VideoVariant(
                            id=f"video_{uuid.uuid4().hex[:8]}",
                            url=video_result["video_url"],
                            prompt_used=prompt,
                            audio_url=audio_url,
                            source_image_id=None,  # Don't set this to avoid complications
                        )
                        asset_unit.video_variants.append(video_variant)

                        # Auto-select the first generated video
                        if not asset_unit.selected_video_id:
                            asset_unit.selected_video_id = video_variant.id

                        generated_videos.append(video_variant)
                        logger.info(f"Generated motion ref video: {video_variant.id}")
                    else:
                        # For scenes and props, create VideoTask and add to asset's video_assets
                        video_task = VideoTask(
                            id=f"video_{uuid.uuid4().hex[:8]}",
                            project_id=script_id,
                            asset_id=asset_id,
                            image_url=source_image_url,
                            prompt=prompt,
                            status="completed",  # Since generation is done in this step
                            video_url=video_result["video_url"],
                            duration=duration,
                            created_at=time.time(),
                            generate_audio=bool(audio_url),
                            model="wan2.6-i2v",
                            generation_mode="i2v",  # Image to video (motion reference)
                        )

                        # Add to the asset's video_assets
                        target_asset.video_assets.append(video_task)
                        generated_videos.append(video_task)
                        logger.info(
                            f"Generated motion ref video for {asset_type}: {video_task.id}"
                        )
            except Exception as e:
                logger.error(
                    f"Failed to generate motion ref video for {asset_type}: {e}"
                )

        # For character assets, update the AssetUnit
        if asset_type in ["full_body", "head_shot"]:
            # Ensure AssetUnit exists
            if asset_unit is None:
                asset_unit = AssetUnit()
                setattr(target_asset, asset_type, asset_unit)

            asset_unit.video_prompt = prompt
            asset_unit.video_updated_at = time.time()
        # For scene and prop assets, the video tasks are already added in the generation loop above

        if batch_size > 0 and not generated_videos:
            raise RuntimeError(
                f"Failed to generate any motion reference videos for {asset_type}"
            )

        self._save_data()
        return script

    def generate_storyboard_render(
        self,
        script_id: str,
        frame_id: str,
        composition_data: Optional[Dict[str, Any]],
        prompt: str,
        batch_size: int = 1,
    ) -> Script:
        """Step 3b: Render a specific frame from composition data."""
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        frame = next((f for f in script.frames if f.id == frame_id), None)
        if not frame:
            raise ValueError(f"Frame {frame_id} not found")

        frame.status = GenerationStatus.PROCESSING
        if composition_data:
            frame.composition_data = composition_data
        frame.image_prompt = prompt
        self._save_data()

        try:
            # Extract reference image URL from composition data if available
            ref_image_url = None
            ref_image_urls = []

            if composition_data:
                ref_image_url = composition_data.get("reference_image_url")
                ref_image_urls = composition_data.get("reference_image_urls", [])

            ref_image_paths = []

            # Resolve multiple paths
            for url in ref_image_urls:
                if not url:
                    continue
                if is_object_key(url) or url.startswith("http"):
                    ref_image_paths.append(url)
                else:
                    potential_path = _safe_resolve_path("output", url)
                    if os.path.exists(potential_path):
                        ref_image_paths.append(potential_path)

            # Also handle single path if provided (legacy support)
            if ref_image_url and ref_image_url not in ref_image_urls:
                if is_object_key(ref_image_url) or ref_image_url.startswith("http"):
                    if ref_image_url not in ref_image_paths:
                        ref_image_paths.append(ref_image_url)
                else:
                    potential_path = _safe_resolve_path("output", ref_image_url)
                    if os.path.exists(potential_path):
                        if potential_path not in ref_image_paths:
                            ref_image_paths.append(potential_path)

            # Use the first path as ref_image_path for legacy generator support if needed
            ref_image_path = ref_image_paths[0] if ref_image_paths else None

            # Use the prompt as-is from frontend (already contains style)
            final_prompt = prompt

            # Update frame with final prompt
            frame.image_prompt = final_prompt

            # Resolve assets across Episode → Series → Global layers so
            # shared/global characters & scenes are usable when rendering
            # this frame (frame id references are left unchanged).
            resolved = self.resolve_episode_assets(script)
            # Find scene for this frame
            scene = next(
                (s for s in resolved["scenes"] if s.id == frame.scene_id), None
            )

            # Get effective size from storyboard_aspect_ratio
            from .assets import ASPECT_RATIO_TO_SIZE

            storyboard_aspect_ratio = script.model_settings.storyboard_aspect_ratio
            effective_size = ASPECT_RATIO_TO_SIZE.get(
                storyboard_aspect_ratio, "1024*576"
            )  # Default to landscape

            # Use model from settings
            i2i_model = script.model_settings.i2i_model
            logger.info(
                f"Rendering frame {frame_id} using model {i2i_model} with {len(ref_image_paths)} reference images"
            )
            if len(ref_image_urls) > 0:
                logger.debug(f"Original reference URLs from frontend: {ref_image_urls}")

            # Call generator
            self.storyboard_generator.generate_frame(
                frame,
                resolved["characters"],
                scene,
                ref_image_path=ref_image_path,
                ref_image_paths=ref_image_paths,
                prompt=final_prompt,
                batch_size=batch_size,
                size=effective_size,
                model_name=i2i_model,
            )

            self._save_data()
            return script
        except Exception as e:
            frame.status = GenerationStatus.FAILED
            self._save_data()
            raise e
            # 1. Take the composition_data (positions of assets)
            # 2. Construct a composite image (ControlNet input)
            # 3. Call Img2Img with the composite + prompt

            logger.debug(f"Rendering frame {frame_id} with prompt: {prompt}")
            time.sleep(1.5)  # Simulate processing

            # Mock Result
            mock_url = f"https://placehold.co/1280x720/2a2a2a/FFF?text=Rendered+Frame+{frame_id}"
            frame.rendered_image_url = mock_url
            frame.image_url = mock_url  # Update main image too
            frame.status = GenerationStatus.COMPLETED

        except Exception as e:
            logger.error(f"Frame rendering failed: {e}")
            frame.status = GenerationStatus.FAILED

        self._save_data()
        return script

    def generate_video(self, script_id: str) -> Script:
        """Step 4: Generate video clips."""
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        script = self.video_generator.generate_video(script)
        self._save_data()
        return script

    def create_auto_motion_tasks(self, script_id: str) -> list:
        """Group rendered storyboard frames into shots and create I2V tasks for each shot."""
        script = self.get_script(script_id)
        if not script:
            raise ValueError("Script not found")

        def rendered_url(frame):
            unit = getattr(frame, "rendered_image_asset", None)
            variants = getattr(unit, "variants", None) or []
            if variants:
                if getattr(unit, "selected_id", None):
                    chosen = next(
                        (v for v in variants if v.id == unit.selected_id), None
                    )
                    if chosen:
                        return chosen.url
                return variants[-1].url
            return getattr(frame, "image_url", None)

        def size_cat(shot_size):
            text = shot_size or ""
            if any(k in text for k in ("特写", "近景")):
                return "close"
            if any(k in text for k in ("全景", "远景")):
                return "wide"
            return "medium"

        groups = []
        current = []
        prev_key = None
        for frame in script.frames or []:
            url = rendered_url(frame)
            key = (frame.scene_id, size_cat(frame.shot_size))
            if current and (
                key != prev_key or len(current) >= 3 or current[-1].dialogue
            ):
                groups.append(current)
                current = []
            if url:
                current.append(frame)
            prev_key = key
        if current:
            groups.append(current)

        existing_frames = {
            t.frame_id
            for t in (getattr(script, "video_tasks", None) or [])
            if getattr(t, "frame_id", None)
            and t.status in ("pending", "processing", "completed")
        }
        failed_by_frame = {
            t.frame_id: t
            for t in (getattr(script, "video_tasks", None) or [])
            if getattr(t, "frame_id", None) and t.status == "failed"
        }
        retried = 0
        task_ids = []
        for group in groups:
            target = next((f for f in group if rendered_url(f)), None)
            if not target:
                continue
            if target.id in existing_frames:
                continue
            if target.id in failed_by_frame:
                task = failed_by_frame[target.id]
                task.status = "pending"
                task.error = None
                task_ids.append(task.id)
                retried += 1
                continue
            prompt = (
                target.image_prompt_en
                or target.image_prompt
                or target.visual_description
                or target.action_description
                or ""
            )
            duration = min(10, max(3, 2 * len(group)))
            _, task_id = self.create_video_task(
                script_id=script_id,
                image_url=rendered_url(target),
                prompt=prompt,
                duration=duration,
                frame_id=target.id,
                model="wan2.6-i2v",
                generation_mode="i2v",
            )
            task_ids.append(task_id)
        if retried:
            self._save_data()
            logger.info("Auto motion retrying %d failed tasks", retried)
        return task_ids

    def create_video_task(
        self,
        script_id: str,
        image_url: str,
        prompt: str,
        duration: int = 5,
        seed: int = None,
        resolution: str = "720p",
        generate_audio: bool = False,
        audio_url: str = None,
        prompt_extend: bool = True,
        negative_prompt: str = None,
        model: str = "wan2.7-i2v",
        frame_id: str = None,
        shot_type: str = "single",
        generation_mode: str = "i2v",
        reference_video_urls: list = None,
        reference_image_urls: list = None,
        ratio: str = None,
        watermark: Optional[bool] = None,
        mode: str = None,
        sound: str = None,
        cfg_scale: float = None,
        vidu_audio: bool = None,
        movement_amplitude: str = None,
        workbench_tab: Optional[str] = None,
    ) -> Tuple[Script, str]:
        """Creates a new video generation task."""
        script = self.get_script(script_id)
        if not script:
            raise ValueError("Script not found")

        task_id = str(uuid.uuid4())

        # If R2V mode is selected, use the appropriate R2V model
        if generation_mode == "r2v":
            # Skip auto-switch if user already selected an R2V model directly
            if not (model and model.endswith("-r2v")):
                if model and model.startswith("happyhorse-"):
                    model = "happyhorse-1.1-r2v"
                elif model and model.startswith("wan2.7-"):
                    model = "wan2.7-r2v"
                elif model and model.startswith("kling"):
                    model = "kling-v3-r2v"
                elif model and model.startswith("pixverse"):
                    model = "pixverse-c1-r2v"
                elif model and model.startswith("vidu"):
                    model = "viduq3-pro-r2v"
                elif model and model.startswith("seedance"):
                    model = "seedance-2.0-r2v"
                else:
                    model = "wan2.7-r2v"

        # Defensive guard against model⇄mode⇄refs mismatch. Every R2V
        # model needs reference inputs; without them the underlying
        # provider call raises mid-generation, the BG task crashes,
        # and the user sees nothing but a spinner. Catch the
        # inconsistency at task-creation time so the frontend gets a
        # clean 400 instead of a permanently-failed task.
        #
        # Originally we only checked wan2.7-r2v / wan2.6-r2v (the
        # first reported case). Production added happyhorse-1.0-r2v,
        # kling-v3-r2v, pixverse-c1-r2v, pixverse-v5.6-r2v,
        # viduq3-pro-r2v, viduq3-turbo-r2v — all need refs too. We
        # now match on the "-r2v" suffix so new R2V families inherit
        # the check automatically. Only wan2.6-r2v (legacy) takes
        # video refs; everything else takes image refs.
        is_r2v_model = isinstance(model, str) and model.endswith("-r2v")
        if is_r2v_model:
            needs_video_refs = model == "wan2.6-r2v"
            refs = (
                (reference_video_urls or [])
                if needs_video_refs
                else (reference_image_urls or [])
            )
            if not refs:
                kind = "video" if needs_video_refs else "image"
                raise ValueError(
                    f"Model '{model}' is reference-to-video and requires {kind} references, "
                    f"but none were provided. Attach reference {kind}s (use @ in the prompt "
                    "to reference characters / scenes / props) or switch to an I2V model "
                    "(e.g. wan2.7-i2v)."
                )

        # Snapshot the input image to ensure consistency
        snapshot_url = image_url
        try:
            # Resolve source path
            if image_url and not image_url.startswith("http"):
                # Assume relative to output dir
                src_path = _safe_resolve_path("output", image_url)
                if os.path.exists(src_path) and os.path.isfile(src_path):
                    # Create snapshot dir
                    snapshot_dir = os.path.join("output", "video_inputs")
                    os.makedirs(snapshot_dir, exist_ok=True)

                    # Define snapshot path
                    ext = os.path.splitext(os.path.basename(image_url))[1] or ".png"
                    _validate_safe_id(task_id, "task_id")
                    snapshot_filename = f"{task_id}{ext}"
                    snapshot_path = _safe_resolve_path(snapshot_dir, snapshot_filename)

                    # Copy file
                    import shutil

                    shutil.copy2(src_path, snapshot_path)

                    # Update URL to relative path
                    snapshot_url = f"video_inputs/{snapshot_filename}"
        except Exception as e:
            logger.error(f"Failed to snapshot input image: {e}")
            # Fallback to original URL

        # Enrich prompt with dialogue cue when a frame has dialogue text.
        # This gives the video model explicit mouth-movement instructions.
        if frame_id and prompt:
            frame = next((f for f in script.frames if f.id == frame_id), None)
            if frame:
                from .prompt_assembly import enrich_prompt_with_dialogue

                prompt = enrich_prompt_with_dialogue(prompt, frame)

        task = VideoTask(
            id=task_id,
            project_id=script_id,
            frame_id=frame_id,
            image_url=snapshot_url,
            prompt=prompt,
            status="pending",
            duration=duration,
            seed=seed,
            resolution=resolution,
            generate_audio=generate_audio,
            audio_url=audio_url,
            prompt_extend=prompt_extend,
            negative_prompt=negative_prompt,
            model=model,
            shot_type=shot_type,
            generation_mode=generation_mode,
            reference_video_urls=reference_video_urls or [],
            reference_image_urls=reference_image_urls or [],
            ratio=ratio,
            watermark=watermark,
            mode=mode,
            sound=sound,
            cfg_scale=cfg_scale,
            vidu_audio=vidu_audio,
            movement_amplitude=movement_amplitude,
            workbench_tab=workbench_tab,
            created_at=time.time(),
        )

        if not script.video_tasks:
            script.video_tasks = []
        script.video_tasks.append(task)

        self._save_data()
        return script, task_id

    def extract_last_frame(
        self, script_id: str, frame_id: str, video_task_id: str
    ) -> Script:
        """Extract the last frame from a video task and add it as a variant of the frame's rendered_image_asset."""
        from .models import ImageVariant, ImageAsset

        script = self.get_script(script_id)
        if not script:
            raise ValueError("Script not found")

        frame = next((f for f in script.frames if f.id == frame_id), None)
        if not frame:
            raise ValueError("Frame not found")

        # Find the video task
        video_task = next(
            (t for t in script.video_tasks if t.id == video_task_id), None
        )
        if (
            not video_task
            or video_task.status != "completed"
            or not video_task.video_url
        ):
            raise ValueError("Video task not found or not completed")

        # Resolve video path (managed output/ files, temp downloads, or URLs)
        video_path = video_task.video_url
        if video_path.startswith("http"):
            # Download to temp file first
            video_path = self._download_temp_image(video_path)
        elif video_path.startswith("/"):
            # Legacy absolute path: must stay inside the managed output/ tree
            resolved = os.path.realpath(video_path)
            out_base = os.path.realpath("output")
            if not resolved.startswith(out_base + os.sep):
                raise ValueError(
                    f"Video path outside managed output directory: {video_task.video_url}"
                )
            video_path = resolved
        else:
            video_path = _safe_resolve_path("output", video_path)

        if not os.path.exists(video_path):
            raise ValueError(f"Video file not found: {video_path}")

        # Extract last frame using FFmpeg
        ffmpeg_path = get_ffmpeg_path()
        if not ffmpeg_path:
            raise RuntimeError(
                "FFmpeg is required for frame extraction but was not found."
            )

        output_dir = os.path.join("output", "storyboard")
        os.makedirs(output_dir, exist_ok=True)
        # Use the store-backed frame.id (identical to the request frame_id by
        # the lookup above) so the ffmpeg arg carries no request-parameter taint.
        safe_frame_id = _validate_safe_id(frame.id, "frame_id")
        output_filename = f"frame_{safe_frame_id}_lastframe_{uuid.uuid4().hex[:8]}.jpg"
        output_path = _safe_resolve_path(output_dir, output_filename)

        cmd = [
            ffmpeg_path,
            "-sseof",
            "-0.1",
            "-i",
            video_path,
            "-frames:v",
            "1",
            "-q:v",
            "2",
            "-y",
            output_path,
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if result.returncode != 0:
                raise RuntimeError(f"FFmpeg error: {result.stderr}")
        except subprocess.TimeoutExpired:
            raise RuntimeError("FFmpeg frame extraction timed out")

        if not os.path.exists(output_path):
            raise RuntimeError("Failed to extract last frame from video")

        # Upload to OSS if configured
        from ...utils.oss_utils import OSSImageUploader

        uploader = OSSImageUploader()
        oss_url = uploader.upload_image(output_path)
        image_url = oss_url if oss_url else os.path.relpath(output_path, "output")

        # Create new variant
        variant = ImageVariant(
            id=str(uuid.uuid4()),
            url=image_url,
            prompt_used="Extracted last frame from video",
            is_uploaded_source=True,
            upload_type="image",
        )

        # Initialize rendered_image_asset if needed
        if not frame.rendered_image_asset:
            frame.rendered_image_asset = ImageAsset()

        frame.rendered_image_asset.variants.append(variant)
        frame.rendered_image_asset.selected_id = variant.id
        # Also update rendered_image_url so VideoCreator can pick it up
        frame.rendered_image_url = image_url

        script.updated_at = time.time()
        self._save_data()
        return script

    def upload_frame_image(
        self, script_id: str, frame_id: str, image_path: str
    ) -> Script:
        """Upload an image as a variant of the frame's rendered_image_asset."""
        from .models import ImageVariant, ImageAsset

        # Validate that image_path is inside the output directory
        safe_path = _safe_resolve_path(
            "output",
            os.path.relpath(image_path, "output")
            if os.path.isabs(image_path)
            else image_path,
        )

        script = self.get_script(script_id)
        if not script:
            raise ValueError("Script not found")

        frame = next((f for f in script.frames if f.id == frame_id), None)
        if not frame:
            raise ValueError("Frame not found")

        # Upload to OSS if configured
        from ...utils.oss_utils import OSSImageUploader

        uploader = OSSImageUploader()
        oss_url = uploader.upload_image(safe_path)
        image_url = oss_url if oss_url else os.path.relpath(safe_path, "output")

        # Create new variant
        variant = ImageVariant(
            id=str(uuid.uuid4()),
            url=image_url,
            prompt_used="User uploaded image",
            is_uploaded_source=True,
            upload_type="image",
        )

        if not frame.rendered_image_asset:
            frame.rendered_image_asset = ImageAsset()

        frame.rendered_image_asset.variants.append(variant)
        frame.rendered_image_asset.selected_id = variant.id
        # Also update rendered_image_url so VideoCreator can pick it up
        frame.rendered_image_url = image_url

        script.updated_at = time.time()
        self._save_data()
        return script

    def _download_temp_image(self, url: str) -> str:
        """Downloads an image to a temporary file."""
        import requests
        import tempfile

        # If it's a local file path (relative to output)
        if not url.startswith("http"):
            local_path = _safe_resolve_path("output", url)
            if os.path.exists(local_path):
                return local_path

        # Download from URL
        try:
            response = requests.get(url, stream=True)
            response.raise_for_status()

            # Create temp file
            fd, path = tempfile.mkstemp(suffix=".png")
            with os.fdopen(fd, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            return path
        except Exception as e:
            logger.error(f"Failed to download image: {e}")
            raise

    def select_video_for_frame(
        self, script_id: str, frame_id: str, video_id: str
    ) -> Script:
        """Manual select: user pins this video as the active take.

        Sets is_video_pinned=True so subsequent auto_select_latest_video
        calls (fired by polling completion) skip this frame and don't
        overwrite the user's hand-picked choice.
        """
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        frame = next((f for f in script.frames if f.id == frame_id), None)
        if not frame:
            raise ValueError("Frame not found")

        video = next((v for v in script.video_tasks if v.id == video_id), None)
        if not video:
            raise ValueError("Video task not found")

        frame.selected_video_id = video_id
        frame.video_url = video.video_url
        frame.is_video_pinned = True

        self._save_data()
        return script

    def auto_select_latest_video(self, script_id: str, frame_id: str) -> Script:
        """Auto select: pick the latest completed video task for this frame.

        Idempotent. Skips the update entirely if the frame is pinned by the
        user (is_video_pinned=True). Called by the frontend on every task
        completion poll — the pin check is what makes latest-wins respect
        user intent.
        """
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        frame = next((f for f in script.frames if f.id == frame_id), None)
        if not frame:
            raise ValueError("Frame not found")

        if frame.is_video_pinned:
            return script  # user has manually pinned — don't overwrite

        # Latest completed task wins. VideoTask carries created_at
        # (default_factory=time.time); we use it as the "completion order"
        # proxy. Backend doesn't track per-task completion time, but tasks
        # in the same batch are queued at roughly the same created_at and
        # complete in arrival order — close enough for "show me what just
        # came out" UX.
        frame_tasks = [
            t
            for t in script.video_tasks
            if t.frame_id == frame_id
            and t.status == GenerationStatus.COMPLETED
            and t.video_url
        ]
        if not frame_tasks:
            return script  # nothing to select yet

        latest = max(frame_tasks, key=lambda t: getattr(t, "created_at", 0) or 0)
        if frame.selected_video_id == latest.id and frame.video_url == latest.video_url:
            return script  # already selected — no-op

        frame.selected_video_id = latest.id
        frame.video_url = latest.video_url
        # is_video_pinned stays False — this is an auto-select

        self._save_data()
        return script

    def unpin_video(self, script_id: str, frame_id: str) -> Script:
        """Clear the manual pin so auto_select_latest_video resumes.

        Intentionally does NOT touch selected_video_id or video_url — the
        user keeps seeing the same take until the next generation runs
        and auto_select picks a newer one.
        """
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        frame = next((f for f in script.frames if f.id == frame_id), None)
        if not frame:
            raise ValueError("Frame not found")

        if not frame.is_video_pinned:
            return script  # already unpinned — no-op

        frame.is_video_pinned = False
        self._save_data()
        return script

    def _resolve_media_path(self, url: str, suffix: str = "") -> Optional[str]:
        """Resolve a media URL to a local file path.

        Handles three cases:
        1. Local relative path (e.g. 'video/xxx.mp4') → resolve under output/
        2. OSS object key (e.g. 'lumenx/videos/xxx.mp4') → sign URL then download
        3. Full HTTP URL → download directly
        """
        if not url:
            return None

        # Case 1: Try as local path first
        if not url.startswith("http"):
            local_path = _safe_resolve_path("output", url)
            if os.path.exists(local_path):
                return local_path
            # Not found locally — might be an OSS object key
            if is_object_key(url):
                from ...utils.oss_utils import OSSImageUploader

                uploader = OSSImageUploader()
                if uploader.is_configured:
                    url = uploader.sign_url_for_api(url)
                else:
                    logger.error(f"[DUB] File not local and OSS not configured: {url}")
                    return None
            else:
                return None

        # Case 2 & 3: Download from HTTP URL
        import hashlib

        url_hash = hashlib.md5(url.split("?")[0].encode()).hexdigest()[:12]
        cache_dir = os.path.join("output", "cache")
        os.makedirs(cache_dir, exist_ok=True)
        cached = os.path.join(cache_dir, f"{url_hash}{suffix}")
        if os.path.exists(cached) and os.path.getsize(cached) > 0:
            return cached
        try:
            import requests

            resp = requests.get(url, stream=True, timeout=60)
            resp.raise_for_status()
            with open(cached, "wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    f.write(chunk)
            logger.info(f"[DUB] Downloaded remote media -> {cached}")
            return cached
        except Exception as e:
            logger.error(f"[DUB] Failed to download media: {e}")
            if os.path.exists(cached):
                os.remove(cached)
            return None

    def _warmup_demucs_model(self):
        """Pre-download htdemucs model at startup so first dub request is fast."""
        try:
            from demucs.pretrained import get_model

            get_model("htdemucs")
            logger.info("[DUB] Demucs htdemucs model ready")
            self._demucs_ready.set()
        except Exception as e:
            self._demucs_error = str(e)
            self._demucs_ready.set()
            logger.warning(f"[DUB] Demucs model warmup failed: {e}")

    def _separate_background_audio(
        self, video_path: str, work_dir: str
    ) -> Optional[str]:
        """Extract audio from video and separate background (no_vocals) using Demucs.

        Returns the path to the background audio WAV file, or None if
        separation fails (caller falls back to simple replacement).
        """
        ffmpeg_path = get_ffmpeg_path()
        extracted_audio = os.path.join(work_dir, "original_audio.wav")

        # Step 1: Extract audio from video
        extract_cmd = [
            ffmpeg_path,
            "-y",
            "-i",
            video_path,
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "44100",
            "-ac",
            "2",
            extracted_audio,
        ]
        try:
            result = subprocess.run(extract_cmd, capture_output=True, timeout=30)
            if result.returncode != 0 or not os.path.exists(extracted_audio):
                logger.warning(
                    "[DUB] No audio track in source video, skipping separation"
                )
                return None
        except Exception as e:
            logger.warning(f"[DUB] Audio extraction failed: {e}")
            return None

        # Check if extracted audio has any content (some videos are silent)
        if os.path.getsize(extracted_audio) < 1000:
            logger.info("[DUB] Source video has negligible audio, skipping separation")
            return None

        # Step 2: Run Demucs separation (two-stems: vocals + no_vocals)
        # Wait for background model warmup to finish (avoids duplicate download)
        if not self._demucs_ready.wait(timeout=120):
            raise RuntimeError("Demucs 模型正在下载中（首次约需30秒），请稍后重试。")

        try:
            import demucs.separate

            demucs.separate.main(
                [
                    "--two-stems",
                    "vocals",
                    "-n",
                    "htdemucs",
                    "--out",
                    work_dir,
                    extracted_audio,
                ]
            )
        except Exception as e:
            logger.warning(
                f"[DUB] Demucs separation failed: {e}, falling back to simple replacement"
            )
            return None

        # Demucs outputs to: {work_dir}/htdemucs/original_audio/no_vocals.wav
        bg_path = os.path.join(work_dir, "htdemucs", "original_audio", "no_vocals.wav")
        if not os.path.exists(bg_path):
            # Try alternate path structures
            for root, dirs, files in os.walk(work_dir):
                if "no_vocals.wav" in files:
                    bg_path = os.path.join(root, "no_vocals.wav")
                    break

        if os.path.exists(bg_path):
            logger.info(f"[DUB] Background audio separated successfully: {bg_path}")
            return bg_path

        logger.warning(
            "[DUB] Demucs output not found, falling back to simple replacement"
        )
        return None

    def _ensure_bg_audio_cached(
        self, frame, video_path: str, video_url: str
    ) -> Optional[str]:
        """Ensure background audio is separated and cached for this frame's video.

        Returns absolute path to bg audio WAV, or None if video has no audio.
        Caches result to output/audio/bg_{frame_id}.wav — only re-runs Demucs
        if video source changed.
        """
        if frame.bg_audio_url and frame.bg_audio_source_video == video_url:
            cached_path = _safe_resolve_path("output", frame.bg_audio_url)
            if os.path.exists(cached_path):
                logger.info(f"[DUB] Background audio cache hit: {frame.bg_audio_url}")
                return cached_path

        import tempfile
        import shutil

        work_dir = tempfile.mkdtemp(prefix="demucs_")
        try:
            bg_path = self._separate_background_audio(video_path, work_dir)
            if not bg_path:
                frame.bg_audio_url = None
                frame.bg_audio_source_video = video_url
                return None

            cache_filename = f"bg_{frame.id}.wav"
            cache_path = _safe_resolve_path(
                os.path.join("output", "audio"), cache_filename
            )
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            shutil.copy2(bg_path, cache_path)

            frame.bg_audio_url = f"audio/{cache_filename}"
            frame.bg_audio_source_video = video_url
            logger.info(f"[DUB] Background audio cached: {cache_filename}")
            return cache_path
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    def preview_dub(
        self, script_id: str, frame_id: str, video_task_id: str, offset_ms: int = 0
    ) -> "Script":
        """Generate a preview dubbed video (Demucs cached + fast adelay+amix+mux).

        Replaces any existing preview_video_url (lazy cleanup).
        Does NOT touch dubbed_video_url.
        """
        _validate_safe_id(script_id, "script_id")
        # Force numeric type so the adelay filter string is provably shell-safe.
        offset_ms = int(offset_ms)
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        frame = next((f for f in script.frames if f.id == frame_id), None)
        if not frame:
            raise ValueError(f"Frame {frame_id} not found")

        if not frame.audio_url:
            raise ValueError(
                "Frame has no TTS audio (audio_url). Generate dialogue audio first."
            )

        video_task = next(
            (t for t in script.video_tasks if t.id == video_task_id), None
        )
        if not video_task or not video_task.video_url:
            raise ValueError(
                f"Video task {video_task_id} not found or has no video_url"
            )

        ffmpeg_path = get_ffmpeg_path()
        if not ffmpeg_path:
            raise RuntimeError(
                "FFmpeg is required for audio dubbing but was not found."
            )

        video_path = self._resolve_media_path(video_task.video_url, suffix=".mp4")
        tts_path = self._resolve_media_path(frame.audio_url, suffix=".mp3")

        if not video_path or not os.path.exists(video_path):
            raise ValueError(f"Video file not found: {video_task.video_url}")
        if not tts_path or not os.path.exists(tts_path):
            raise ValueError(f"Audio file not found: {frame.audio_url}")
        if os.path.getsize(tts_path) < 1000:
            raise ValueError(
                "TTS audio file is invalid or empty. Please regenerate dialogue audio."
            )

        # Delete old preview (lazy cleanup)
        if frame.preview_video_url:
            old_preview = _safe_resolve_path("output", frame.preview_video_url)
            if os.path.exists(old_preview):
                try:
                    os.remove(old_preview)
                except OSError:
                    pass

        # frame.id comes from the store (== frame_id), keeping ffmpeg args taint-free.
        output_filename = f"preview_{frame.id}_{int(time.time())}.mp4"
        output_path = _safe_resolve_path(
            os.path.join("output", "video"), output_filename
        )
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Ensure background audio is cached (Demucs runs only on first call or video change)
        bg_audio_path = self._ensure_bg_audio_cached(
            frame, video_path, video_task.video_url
        )

        import tempfile

        work_dir = tempfile.mkdtemp(prefix="dub_mix_")
        try:
            if bg_audio_path:
                mixed_audio = os.path.join(work_dir, "mixed.wav")
                delay_str = f"{offset_ms}|{offset_ms}"

                mix_cmd = [
                    ffmpeg_path,
                    "-y",
                    "-i",
                    bg_audio_path,
                    "-i",
                    tts_path,
                    "-filter_complex",
                    f"[1:a]adelay={delay_str}[tts];[0:a][tts]amix=inputs=2:duration=first:weights=1 1[out]",
                    "-map",
                    "[out]",
                    "-ac",
                    "2",
                    "-ar",
                    "44100",
                    mixed_audio,
                ]

                logger.info(f"[DUB] Mixing TTS with background (adelay={offset_ms}ms)")
                subprocess.run(mix_cmd, check=True, capture_output=True, timeout=60)

                if not os.path.exists(mixed_audio):
                    raise RuntimeError("Audio mixing failed: output file not created")

                mux_cmd = [
                    ffmpeg_path,
                    "-y",
                    "-i",
                    video_path,
                    "-i",
                    mixed_audio,
                    "-map",
                    "0:v",
                    "-map",
                    "1:a",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-movflags",
                    "+faststart",
                    output_path,
                ]
                subprocess.run(mux_cmd, check=True, capture_output=True, timeout=60)
            else:
                delay_str = f"{offset_ms}|{offset_ms}"
                cmd = [
                    ffmpeg_path,
                    "-y",
                    "-i",
                    video_path,
                    "-i",
                    tts_path,
                    "-filter_complex",
                    f"[1:a]adelay={delay_str}[tts];[tts]apad[out]",
                    "-map",
                    "0:v",
                    "-map",
                    "[out]",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-movflags",
                    "+faststart",
                    output_path,
                ]
                logger.info(f"[DUB] Simple replacement with adelay={offset_ms}ms")
                subprocess.run(cmd, check=True, capture_output=True, timeout=120)

        except subprocess.CalledProcessError as e:
            stderr_msg = e.stderr.decode() if e.stderr else "No error output"
            logger.error(f"[DUB] FFmpeg failed: {stderr_msg[:400]}")
            raise RuntimeError(f"Audio dubbing failed: {stderr_msg[:200]}")
        finally:
            import shutil

            shutil.rmtree(work_dir, ignore_errors=True)

        if not os.path.exists(output_path):
            raise RuntimeError("Preview video was not created")

        frame.preview_video_url = f"video/{output_filename}"
        frame.dubbed_video_task_id = video_task_id
        frame.dub_offset_ms = offset_ms
        self._save_data()

        logger.info(f"[DUB] Preview generated: {output_filename}")
        return script

    def apply_dub(self, script_id: str, frame_id: str) -> "Script":
        """Promote preview_video_url to dubbed_video_url."""
        _validate_safe_id(script_id, "script_id")
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        frame = next((f for f in script.frames if f.id == frame_id), None)
        if not frame:
            raise ValueError(f"Frame {frame_id} not found")

        if not frame.preview_video_url:
            raise ValueError("No preview to apply. Generate a preview first.")

        # Delete old dubbed file
        if frame.dubbed_video_url:
            old_path = _safe_resolve_path("output", frame.dubbed_video_url)
            if os.path.exists(old_path):
                try:
                    os.remove(old_path)
                except OSError:
                    pass

        frame.dubbed_video_url = frame.preview_video_url
        frame.preview_video_url = None
        self._save_data()

        logger.info(f"[DUB] Applied: {frame.dubbed_video_url}")
        return script

    def revert_dub(self, script_id: str, frame_id: str) -> "Script":
        """Revert dubbing — clear dubbed and preview, keep bg cache."""
        _validate_safe_id(script_id, "script_id")
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        frame = next((f for f in script.frames if f.id == frame_id), None)
        if not frame:
            raise ValueError(f"Frame {frame_id} not found")

        for url_field in ("dubbed_video_url", "preview_video_url"):
            url = getattr(frame, url_field)
            if url:
                path = _safe_resolve_path("output", url)
                if os.path.exists(path):
                    try:
                        os.remove(path)
                    except OSError:
                        pass
                setattr(frame, url_field, None)

        frame.dub_offset_ms = 0
        frame.dubbed_video_task_id = None
        self._save_data()
        return script

    def merge_videos(self, script_id: str) -> Script:
        """Step 5b: Merge selected videos into a single file."""
        _validate_safe_id(script_id, "script_id")
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        logger.info(f"[MERGE] Starting video merge for script {script_id}")

        # Check if ffmpeg is available (prioritize bundled version)
        ffmpeg_path = get_ffmpeg_path()
        if not ffmpeg_path:
            install_instructions = get_ffmpeg_install_instructions()
            error_msg = (
                "FFmpeg is required for video merging but was not found.\n\n"
                f"{install_instructions}\n\n"
                "After installation, restart the application."
            )
            logger.error(f"[MERGE] FFmpeg not found. {error_msg}")
            raise RuntimeError(error_msg)

        # Log ffmpeg version for debugging
        try:
            version_result = subprocess.run(
                [ffmpeg_path, "-version"], capture_output=True, text=True, timeout=5
            )
            if version_result.returncode == 0:
                version_line = (
                    version_result.stdout.split("\n")[0]
                    if version_result.stdout
                    else "Unknown"
                )
                logger.debug(f"[MERGE] Using FFmpeg: {version_line}")
                logger.debug(f"[MERGE] FFmpeg path: {ffmpeg_path}")
            else:
                logger.warning(
                    f"[MERGE] Could not get FFmpeg version (exit code {version_result.returncode})"
                )
        except Exception as e:
            logger.warning(f"[MERGE] Could not get FFmpeg version: {e}")

        # Collect video paths
        video_paths = []
        for i, frame in enumerate(script.frames):
            logger.info(
                f"[MERGE] Processing frame {i + 1}/{len(script.frames)}: {frame.id}"
            )

            # Prefer dubbed version (TTS audio already overlaid with lip-sync offset)
            if frame.dubbed_video_url:
                dubbed_path = _safe_resolve_path("output", frame.dubbed_video_url)
                if os.path.exists(dubbed_path):
                    logger.debug(
                        f"[MERGE]   -> Using dubbed video: {frame.dubbed_video_url}"
                    )
                    video_paths.append(frame.dubbed_video_url)
                    continue
                else:
                    logger.warning(
                        f"[MERGE]   -> Dubbed video file missing: {dubbed_path}, falling back"
                    )

            if not frame.selected_video_id:
                # Try to find a default completed video
                default_video = next(
                    (
                        v
                        for v in script.video_tasks
                        if v.frame_id == frame.id and v.status == "completed"
                    ),
                    None,
                )
                if default_video and default_video.video_url:
                    logger.debug(
                        f"[MERGE]   -> Using default video: {default_video.video_url}"
                    )
                    video_paths.append(default_video.video_url)
                else:
                    logger.warning(
                        f"[MERGE]   -> No video selected or available, skipping"
                    )
                continue

            video = next(
                (v for v in script.video_tasks if v.id == frame.selected_video_id), None
            )
            if video and video.video_url:
                logger.debug(f"[MERGE]   -> Selected video: {video.video_url}")
                video_paths.append(video.video_url)
            else:
                logger.warning(
                    f"[MERGE]   -> Selected video {frame.selected_video_id} not found or has no URL"
                )

        if not video_paths:
            logger.error("[MERGE] No videos found to merge!")
            raise ValueError(
                "No videos selected to merge. Please select videos for each frame first."
            )

        logger.info(f"[MERGE] Found {len(video_paths)} videos to merge")

        # Create file list for ffmpeg
        # script.id comes from the store (== script_id), keeping ffmpeg args taint-free.
        list_path = _safe_resolve_path("output", f"merge_list_{script.id}.txt")
        abs_video_paths = []

        with open(list_path, "w") as f:
            for path in video_paths:
                # Resolve to absolute path
                if not path.startswith("http"):
                    abs_path = _safe_resolve_path("output", path)
                    if os.path.exists(abs_path):
                        f.write(f"file '{abs_path}'\n")
                        abs_video_paths.append(abs_path)
                        logger.debug(f"[MERGE] Added to list: {abs_path}")
                    else:
                        logger.warning(f"[MERGE] Video file not found: {abs_path}")

        if not abs_video_paths:
            logger.error("[MERGE] No valid video files found on disk!")
            raise ValueError(
                "No valid video files found. The video files may have been deleted or moved."
            )

        logger.info(f"[MERGE] Merge list created with {len(abs_video_paths)} videos")

        # Output path
        output_filename = f"merged_{script.id}_{int(time.time())}.mp4"
        output_path = _safe_resolve_path(
            os.path.join("output", "video"), output_filename
        )
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        logger.debug(f"[MERGE] Output path: {output_path}")

        # Log video file details for debugging
        for i, path in enumerate(abs_video_paths):
            try:
                size_mb = os.path.getsize(path) / (1024 * 1024)
                logger.debug(
                    f"[MERGE] Input video {i + 1}: {os.path.basename(path)} ({size_mb:.2f} MB)"
                )
            except Exception as e:
                logger.warning(f"[MERGE] Could not get size for video {i + 1}: {e}")

        # Run ffmpeg
        # Use re-encoding for better compatibility (slower but more reliable)
        # -c:v libx264 -c:a aac ensures consistent output format
        cmd = [
            ffmpeg_path,
            "-y",  # Use the detected ffmpeg path
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            list_path,
            "-c:v",
            "libx264",  # Re-encode video with H.264
            "-crf",
            "23",  # Quality (lower = better, 23 is default)
            "-preset",
            "fast",  # Encoding speed
            "-c:a",
            "aac",  # Re-encode audio with AAC
            "-b:a",
            "128k",  # Audio bitrate
            "-movflags",
            "+faststart",  # Web optimization
            output_path,
        ]

        logger.debug(f"[MERGE] Running FFmpeg command: {' '.join(cmd)}")
        logger.debug(f"[MERGE] Platform: {platform.system()} {platform.release()}")

        try:
            result = subprocess.run(
                cmd, check=True, capture_output=True, timeout=600
            )  # 10 min timeout for re-encoding
            logger.debug(
                f"[MERGE] FFmpeg stdout: {result.stdout.decode()[:500] if result.stdout else 'empty'}"
            )
            logger.info(f"[MERGE] FFmpeg completed successfully")

            # Update script with merged video path
            # Use 'videos/' (plural) to match the /files/videos route
            script.merged_video_url = f"videos/{output_filename}"

            # Verify file was created and log details
            if os.path.exists(output_path):
                file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
                logger.info(
                    f"[MERGE] ✅ Merged video created successfully: {output_filename} ({file_size_mb:.2f} MB)"
                )
                logger.info(
                    f"[MERGE] ✅ Video accessible at: /files/videos/{output_filename}"
                )
            else:
                logger.error(
                    f"[MERGE] ❌ Merged video file NOT found at: {output_path}"
                )
                raise RuntimeError(
                    f"Video merge completed but output file not found: {output_path}"
                )

            # PR-3l · Pass 2: BGM mux. If script.bgm_url is set and the BGM
            # file exists, overlay it under the existing audio track at the
            # configured mix level. Dialogue stays on the original track of
            # the per-frame videos (sound-driven I2V already embedded it);
            # a future enhancement can swap to per-frame dialogue overlay.
            try:
                mixed_path = self._maybe_apply_bgm_mux(
                    script,
                    output_path,
                    ffmpeg_path,
                )
                if mixed_path:
                    # Replace the concat output with the mixed one (same filename)
                    os.replace(mixed_path, output_path)
                    logger.info(
                        f"[MERGE] ✅ BGM mux applied — final file: {output_filename}"
                    )
            except Exception as bgm_err:
                # BGM is optional; log + carry on with the silent video
                logger.warning(f"[MERGE] BGM mux skipped due to error: {bgm_err}")

            self._save_data()

            # Cleanup list file
            if os.path.exists(list_path):
                os.remove(list_path)

            return script
        except subprocess.TimeoutExpired:
            logger.error("[MERGE] FFmpeg timed out after 600 seconds")
            raise RuntimeError("FFmpeg timed out. The videos may be too large.")
        except subprocess.CalledProcessError as e:
            stderr_msg = e.stderr.decode() if e.stderr else "No error output"
            stdout_msg = e.stdout.decode() if e.stdout else "No output"

            # Log full details for debugging
            logger.error(f"[MERGE] FFmpeg failed with exit code {e.returncode}")
            logger.error(f"[MERGE] FFmpeg command: {' '.join(cmd)}")
            logger.error(f"[MERGE] FFmpeg stderr: {stderr_msg}")
            logger.error(f"[MERGE] FFmpeg stdout: {stdout_msg}")
            logger.error(
                f"[MERGE] Video files attempted: {[os.path.basename(p) for p in abs_video_paths]}"
            )

            # Extract user-friendly error message
            user_msg = self._extract_ffmpeg_error_message(stderr_msg, abs_video_paths)
            raise RuntimeError(user_msg)

    def _maybe_apply_bgm_mux(
        self,
        script: Script,
        video_path: str,
        ffmpeg_path: str,
    ) -> Optional[str]:
        """PR-3l · Overlay BGM at the configured mix level on top of the
        already-merged video. Returns the path of the new file, or None
        when no BGM is configured / the file is missing.

        Strategy: 2-input filter — amix the existing video audio (volume =
        dialogue_level/100) with the looped BGM (volume = bgm_level/100).
        SFX track will be added in a later pass when SFX files exist.
        """
        bgm_rel = (script.bgm_url or "").strip()
        if not bgm_rel:
            return None
        bgm_abs = _safe_resolve_path("output", bgm_rel)
        if not os.path.exists(bgm_abs):
            logger.info(f"[MERGE/BGM] preset file missing — {bgm_abs}; skipping mux")
            return None

        mix = script.mix_settings or {"dialogue": 100, "bgm": 35, "sfx": 60}
        dial = max(0, min(100, int(mix.get("dialogue", 100)))) / 100.0
        bgm_lvl = max(0, min(100, int(mix.get("bgm", 35)))) / 100.0

        mixed_path = video_path.replace(".mp4", "_mixed.mp4")
        # -stream_loop -1 loops BGM until shortest (the video) ends.
        # apad on the dialogue side avoids amix cutting early on silence.
        filter_complex = (
            f"[0:a]volume={dial:.3f},apad[a0];"
            f"[1:a]volume={bgm_lvl:.3f},aloop=loop=-1:size=2e9[a1];"
            f"[a0][a1]amix=inputs=2:duration=first:dropout_transition=0[aout]"
        )
        cmd = [
            ffmpeg_path,
            "-y",
            "-i",
            video_path,
            "-stream_loop",
            "-1",
            "-i",
            bgm_abs,
            "-filter_complex",
            filter_complex,
            "-map",
            "0:v",
            "-map",
            "[aout]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            mixed_path,
        ]
        logger.info(
            f"[MERGE/BGM] muxing BGM dial={dial:.2f} bgm={bgm_lvl:.2f} — {os.path.basename(bgm_abs)}"
        )
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=300)
        except subprocess.CalledProcessError as e:
            stderr_msg = e.stderr.decode() if e.stderr else ""
            logger.warning(f"[MERGE/BGM] ffmpeg failed: {stderr_msg[:400]}")
            return None
        if not os.path.exists(mixed_path):
            logger.warning(f"[MERGE/BGM] mixed output not found: {mixed_path}")
            return None
        return mixed_path

    def _extract_ffmpeg_error_message(self, stderr: str, video_paths: List[str]) -> str:
        """
        Extract a user-friendly error message from ffmpeg stderr output.

        Args:
            stderr: The stderr output from ffmpeg
            video_paths: List of video file paths that were being processed

        Returns:
            A user-friendly error message
        """
        if not stderr:
            return (
                "FFmpeg merge failed with no error output. Please check the log files."
            )

        stderr_lower = stderr.lower()

        # Common error patterns with user-friendly messages
        if "no such file or directory" in stderr_lower:
            return (
                "One or more video files could not be found.\n"
                "The videos may have been deleted or moved.\n"
                "Please try regenerating the missing videos."
            )

        if (
            "invalid data found" in stderr_lower
            or "invalid file" in stderr_lower
            or "moov atom not found" in stderr_lower
        ):
            return (
                "One or more video files are corrupted or incomplete.\n"
                "This can happen if video generation was interrupted.\n"
                "Please try regenerating the affected videos."
            )

        if "codec" in stderr_lower and (
            "not supported" in stderr_lower or "unknown" in stderr_lower
        ):
            return (
                "Video codec compatibility issue detected.\n"
                "The video format may not be supported by your FFmpeg installation.\n"
                "Try updating FFmpeg to the latest version."
            )

        if "permission denied" in stderr_lower or "access is denied" in stderr_lower:
            return (
                "Permission denied when accessing video files.\n"
                "Please check that the application has read/write permissions\n"
                "for the output directory."
            )

        if "disk full" in stderr_lower or "no space" in stderr_lower:
            return (
                "Insufficient disk space to create the merged video.\n"
                "Please free up some space and try again."
            )

        if (
            "height not divisible" in stderr_lower
            or "width not divisible" in stderr_lower
        ):
            return (
                "Video resolution compatibility issue.\n"
                "The videos have incompatible dimensions.\n"
                "This should not happen - please report this issue."
            )

        if "invalid argument" in stderr_lower:
            # Check if it's related to file list
            if any(
                "filelist" in line.lower() or "concat" in line.lower()
                for line in stderr.split("\n")
            ):
                return (
                    "FFmpeg could not read the video file list.\n"
                    "This might be a file path encoding issue.\n"
                    "Please ensure video filenames don't contain special characters."
                )

        # Fallback: extract the most relevant error line
        # Usually the last non-empty line before the final summary
        error_lines = [line.strip() for line in stderr.split("\n") if line.strip()]
        if error_lines:
            # Look for lines that seem like actual errors (contain "error", "failed", etc.)
            for line in reversed(error_lines):
                line_lower = line.lower()
                if any(
                    keyword in line_lower
                    for keyword in ["error", "failed", "invalid", "cannot", "unable"]
                ):
                    # Truncate if too long
                    if len(line) > 200:
                        line = line[:200] + "..."
                    return f"FFmpeg error: {line}\n\nPlease check the application logs for more details."

            # If no error keyword found, use last line
            last_line = error_lines[-1]
            if len(last_line) > 200:
                last_line = last_line[:200] + "..."
            return f"FFmpeg merge failed: {last_line}\n\nPlease check the application logs for more details."

        return "FFmpeg merge failed with unknown error. Please check the application logs for details."

    def create_asset_video_task(
        self,
        script_id: str,
        asset_id: str,
        asset_type: str,
        prompt: str,
        duration: int = 5,
        aspect_ratio: str = None,
    ) -> Tuple[Script, str]:
        """Creates a new video generation task for an asset (R2V)."""
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        # Find asset
        target_asset = None
        if asset_type == "character":
            target_asset = next(
                (c for c in script.characters if c.id == asset_id), None
            )
        elif asset_type == "scene":
            target_asset = next((s for s in script.scenes if s.id == asset_id), None)
        elif asset_type == "prop":
            target_asset = next((p for p in script.props if p.id == asset_id), None)

        if not target_asset:
            raise ValueError(f"Asset {asset_id} of type {asset_type} not found")

        # Use main image as reference
        image_url = target_asset.image_url
        if not image_url:
            # Try fallback for character
            if asset_type == "character":
                image_url = target_asset.full_body_image_url or target_asset.avatar_url

        if not image_url:
            raise ValueError("Asset has no reference image")

        # Save prompt to asset
        if prompt:
            target_asset.video_prompt = prompt

        task_id = str(uuid.uuid4())

        # Create VideoTask
        task = VideoTask(
            id=task_id,
            project_id=script_id,
            asset_id=asset_id,  # Link to asset
            image_url=image_url,
            prompt=prompt or f"Cinematic shot of {target_asset.name}",
            status="pending",
            duration=duration,
            model=script.model_settings.r2v_model
            if hasattr(script.model_settings, "r2v_model")
            and script.model_settings.r2v_model
            else "wan2.7-r2v",
            generation_mode="r2v",
            created_at=time.time(),
        )

        # Add to script.video_tasks for global tracking
        if not script.video_tasks:
            script.video_tasks = []
        script.video_tasks.append(task)

        # Add to asset's video_assets list
        if not target_asset.video_assets:
            target_asset.video_assets = []
        target_asset.video_assets.append(task)

        self._save_data()
        return script, task_id

    def process_video_task(self, script_id: str, task_id: str):
        """Processes a video task."""
        script = self.get_script(script_id)
        if not script:
            logger.error(f"Script {script_id} not found for task {task_id}")
            return

        task = next((t for t in script.video_tasks if t.id == task_id), None)

        if not task:
            logger.error(f"Task {task_id} not found in script {script_id}")
            return

        self.task_manager.register(
            task_id,
            kind="video",
            title=f"视频生成 · {getattr(script, 'title', script_id)}",
            project_id=script_id,
            series_id=getattr(script, "series_id", None),
            asset_id=task.asset_id,
            frame_id=getattr(task, "frame_id", None),
        )

        try:
            self.task_manager.checkpoint(task_id)
            # Update status to processing
            task.status = "processing"

            # Video models understand English best; translate once and cache.
            gen_prompt = task.prompt
            try:
                if not getattr(task, "prompt_en", None) and any(
                    "\u4e00" <= ch <= "\u9fff" for ch in (task.prompt or "")
                ):
                    from .prompt_translate import to_english_prompt

                    task.prompt_en = to_english_prompt(task.prompt) or None
                if getattr(task, "prompt_en", None):
                    gen_prompt = task.prompt_en
            except Exception:
                pass
            self._save_data()

            # Download image to temp file
            img_path = None
            if task.image_url:
                img_path = self._download_temp_image(task.image_url)

            self.task_manager.checkpoint(task_id)

            # Generate video
            output_filename = f"video_{task_id}.mp4"
            output_path = os.path.join("output", "video", output_filename)
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            # Handle Audio Logic
            # 1. Silent: audio_url=None, audio=False
            # 2. AI Sound: audio_url=None, audio=True
            # 3. Sound Driven: audio_url=URL (audio param ignored)

            final_audio_url = None
            final_generate_audio = False

            if task.audio_url:
                # Sound Driven Mode
                final_audio_url = task.audio_url
                final_generate_audio = False  # API says audio param ignored if url present, but let's be explicit
            elif task.generate_audio:
                # AI Sound Mode
                final_audio_url = None
                final_generate_audio = True
            else:
                # Silent Mode
                final_audio_url = None
                final_generate_audio = False

            # Ensure img_url is passed correctly for OSS
            img_url = task.image_url

            # Route to the appropriate model based on task.model
            model_name = task.model or ""
            model_name_lower = model_name.lower()
            backend = self._resolve_video_backend(model_name)
            use_vendor_kling = backend == "vendor" and (
                model_name_lower.startswith("kling-")
                or model_name_lower.startswith("kling/kling-")
            )
            use_vendor_vidu = backend == "vendor" and (
                model_name_lower.startswith("vidu")
                or model_name_lower.startswith("viduq2")
                or model_name_lower.startswith("viduq3")
                or model_name_lower.startswith("vidu/vidu")
            )
            use_mulerouter = backend == "mulerouter" and (
                model_name_lower.startswith("seedance")
            )

            if use_mulerouter:
                if self._mulerouter_video_model is None:
                    from ...models.mulerouter import MuleRouterVideoModel

                    self._mulerouter_video_model = MuleRouterVideoModel({})
                video_path, _ = self._mulerouter_video_model.generate(
                    prompt=gen_prompt,
                    output_path=output_path,
                    img_url=img_url,
                    img_path=img_path,
                    duration=task.duration,
                    resolution=task.resolution,
                    aspect_ratio=task.ratio or "16:9",
                    seed=task.seed,
                    watermark=bool(task.watermark)
                    if task.watermark is not None
                    else False,
                    generation_mode=task.generation_mode,
                    ref_image_urls=task.reference_image_urls
                    if task.generation_mode == "r2v"
                    else None,
                )
            elif use_vendor_kling:
                # Use Kling model (cached)
                if self._kling_model is None:
                    from ...models.kling import KlingModel

                    self._kling_model = KlingModel({})
                video_path, _ = self._kling_model.generate(
                    prompt=gen_prompt,
                    output_path=output_path,
                    img_url=img_url,
                    img_path=img_path,
                    duration=task.duration,
                    model=task.model,
                    negative_prompt=task.negative_prompt,
                    aspect_ratio="16:9",
                    mode=task.mode or "std",
                    sound=task.sound or "off",
                    cfg_scale=task.cfg_scale,
                )
            elif use_vendor_vidu:
                # Use Vidu model (cached)
                if self._vidu_model is None:
                    from ...models.vidu import ViduModel

                    self._vidu_model = ViduModel({})
                video_path, _ = self._vidu_model.generate(
                    prompt=gen_prompt,
                    output_path=output_path,
                    img_url=img_url,
                    img_path=img_path,
                    duration=task.duration,
                    model=task.model,
                    resolution=task.resolution,
                    aspect_ratio="16:9",
                    seed=task.seed or 0,
                    audio=task.vidu_audio if task.vidu_audio is not None else True,
                    movement_amplitude=task.movement_amplitude or "auto",
                )
            else:
                # Default: Wanx model
                # Issue 17: persist provider IDs (Bailian / DashScope task_id +
                # request_id) onto our VideoTask the moment wanx gets them, BEFORE
                # the long polling loop. Lets the user copy them from the queue
                # panel even mid-generation if the task hangs.
                def _capture_provider_ids(
                    provider_name: str, ptask_id: Optional[str], preq_id: Optional[str]
                ) -> None:
                    task.provider_name = provider_name
                    task.provider_task_id = ptask_id
                    task.provider_request_id = preq_id
                    try:
                        self._save_data()
                    except Exception:
                        logger.warning(
                            "Failed to persist provider IDs mid-flight; will retry at task completion"
                        )

                video_path, _ = self.video_generator.model.generate(
                    prompt=gen_prompt,
                    output_path=output_path,
                    img_path=img_path,
                    img_url=img_url,
                    duration=task.duration,
                    seed=task.seed,
                    resolution=task.resolution,
                    # Pass new params
                    audio_url=final_audio_url,
                    audio=final_generate_audio,
                    prompt_extend=task.prompt_extend,
                    negative_prompt=task.negative_prompt,
                    model=task.model,
                    shot_type=task.shot_type,
                    ref_video_urls=task.reference_video_urls
                    if task.generation_mode == "r2v"
                    else None,
                    ref_image_urls=task.reference_image_urls
                    if task.generation_mode == "r2v"
                    else None,
                    ratio=task.ratio,
                    # Pass watermark explicitly; wanx.generate's default is False so
                    # None becomes False, matching "leave to provider default = off".
                    watermark=bool(task.watermark)
                    if task.watermark is not None
                    else False,
                    audio_setting=task.audio_setting,
                    camera_motion=None,
                    subject_motion=None,
                    on_provider_ids=_capture_provider_ids,
                )

            # R2V videos have no baked first frame; burn first-appearance
            # calligraphy name plates into the shot. I2V already inherits them
            # from the labeled storyboard image.
            if getattr(task, "generation_mode", "") == "r2v" and getattr(
                task, "frame_id", None
            ):
                try:
                    from .asset_labels import overlay_video_labels

                    frame_obj = next(
                        (f for f in script.frames if f.id == task.frame_id), None
                    )
                    if frame_obj and getattr(frame_obj, "asset_labels", None):
                        overlay_video_labels(output_path, frame_obj.asset_labels)
                except Exception as exc:
                    logger.warning("Asset label overlay failed: %s", exc)

            task.video_url = os.path.relpath(output_path, "output")
            self.task_manager.checkpoint(task_id)
            task.status = "completed"

            # Sync with asset if this is an asset video
            if task.asset_id:
                self._sync_asset_video_task(script, task)
            self.task_manager.finish(task_id, "completed")

        except TaskStopped:
            logger.info(f"Video task {task_id} canceled by user")
            task.status = "failed"
            task.error = "Canceled by user"
            if task.asset_id:
                self._sync_asset_video_task(script, task)
            self.task_manager.finish(task_id, "canceled", error="Canceled by user")
        except Exception as e:
            import traceback

            logger.exception("Failed to process video task")
            logger.error(f"Video generation failed: {e}")
            task.status = "failed"
            if task.asset_id:
                self._sync_asset_video_task(script, task)
            self.task_manager.finish(task_id, "failed", error=str(e))

        self._save_data()

    def _sync_asset_video_task(self, script: Script, task: VideoTask):
        """Syncs the updated task status/url back to the asset's video_assets list."""
        target_asset = None
        # Search in all asset types
        for char in script.characters:
            if char.id == task.asset_id:
                target_asset = char
                break
        if not target_asset:
            for scene in script.scenes:
                if scene.id == task.asset_id:
                    target_asset = scene
                    break
        if not target_asset:
            for prop in script.props:
                if prop.id == task.asset_id:
                    target_asset = prop
                    break

        if target_asset:
            # Find and update the task in the asset's list
            for i, t in enumerate(target_asset.video_assets):
                if t.id == task.id:
                    target_asset.video_assets[i] = task
                    break
            else:
                # Not found, append it (shouldn't happen if created correctly, but good fallback)
                target_asset.video_assets.append(task)

    def delete_asset_video(
        self, script_id: str, asset_id: str, asset_type: str, video_id: str
    ) -> Script:
        """Deletes a video from an asset."""
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        # Find asset
        target_asset = None
        if asset_type == "character":
            target_asset = next(
                (c for c in script.characters if c.id == asset_id), None
            )
        elif asset_type == "scene":
            target_asset = next((s for s in script.scenes if s.id == asset_id), None)
        elif asset_type == "prop":
            target_asset = next((p for p in script.props if p.id == asset_id), None)

        if not target_asset:
            raise ValueError(f"Asset {asset_id} of type {asset_type} not found")

        # Find the task first to get video_url for file deletion
        video_task_to_delete = None
        if script.video_tasks:
            video_task_to_delete = next(
                (v for v in script.video_tasks if v.id == video_id), None
            )

        # Remove from asset's video_assets
        if target_asset.video_assets:
            original_len = len(target_asset.video_assets)
            target_asset.video_assets = [
                v for v in target_asset.video_assets if v.id != video_id
            ]
            if (
                len(target_asset.video_assets) == original_len
                and not video_task_to_delete
            ):
                # Only raise if not found in either place, or just log warning?
                # If found in global list but not asset list, it's weird but we should proceed.
                pass

        # Also remove from script.video_tasks
        if script.video_tasks:
            script.video_tasks = [v for v in script.video_tasks if v.id != video_id]

        # Try to delete the video file
        try:
            if video_task_to_delete and video_task_to_delete.video_url:
                video_path = os.path.join("output", video_task_to_delete.video_url)
                if os.path.exists(video_path):
                    os.remove(video_path)
                    logger.info(f"Deleted video file: {video_path}")
        except Exception as e:
            logger.warning(f"Failed to delete video file: {e}")

        self._save_data()
        return script

    def generate_audio(self, script_id: str) -> Script:
        """Step 5: Generate audio (Dialogue & SFX)."""
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        logger.info(f"Generating audio for script {script.id}")

        for frame in script.frames:
            # Generate Dialogue
            if frame.dialogue:
                speaker = None
                if frame.character_ids:
                    speaker = next(
                        (
                            c
                            for c in script.characters
                            if c.id == frame.character_ids[0]
                        ),
                        None,
                    )

                if speaker:
                    self.audio_generator.generate_dialogue(
                        frame,
                        speaker,
                        speed=speaker.voice_speed,
                        pitch=speaker.voice_pitch,
                        volume=speaker.voice_volume,
                    )

            # Generate SFX (Text-to-Audio)
            if frame.action_description:
                self.audio_generator.generate_sfx(frame)

            # Generate SFX (Video-to-Audio) - if video exists
            if frame.video_url:
                self.audio_generator.generate_sfx_from_video(frame)

            # Generate BGM
            # Simple logic: generate BGM for every frame (or scene start)
            self.audio_generator.generate_bgm(frame)

        self._save_data()
        return script

    def generate_dialogue_line(
        self,
        script_id: str,
        frame_id: str,
        speed: float = 1.0,
        pitch: float = 1.0,
        volume: int = 50,
        instructions: Optional[str] = None,
    ) -> Script:
        """Generates audio for a specific frame with parameters.

        PR-3j: accepts `instructions` (chip emotion + free text). For
        custom voices (clone/design) we resolve the target_model/family
        override here so generation reuses the registered voice model.
        """
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        frame = next((f for f in script.frames if f.id == frame_id), None)
        if not frame:
            raise ValueError("Frame not found")

        dialogue_text = (
            frame.dialogue_structured.line if frame.dialogue_structured else None
        ) or frame.dialogue
        if dialogue_text:
            speaker = None
            if frame.character_ids:
                speaker = next(
                    (c for c in script.characters if c.id == frame.character_ids[0]),
                    None,
                )
            speaker_name = frame.speaker or (
                frame.dialogue_structured.speaker if frame.dialogue_structured else None
            )
            if not speaker and speaker_name:
                key = speaker_name.strip().lower()
                speaker = next(
                    (
                        c
                        for c in script.characters
                        if c.name.strip().lower() == key
                        or key in c.name.strip().lower()
                        or c.name.strip().lower() in key
                    ),
                    None,
                )

            if speaker:
                model_override = None
                family_override = None
                if speaker.voice_id:
                    custom = self.find_custom_voice(speaker.voice_id)
                    if custom:
                        model_override = custom.target_model
                        family_override = custom.family
                self.audio_generator.generate_dialogue(
                    frame,
                    speaker,
                    speed,
                    pitch,
                    volume,
                    instructions=instructions,
                    model_override=model_override,
                    family_override=family_override,
                )

        self._save_data()
        return script

    def bind_voice(
        self, script_id: str, char_id: str, voice_id: str, voice_name: str
    ) -> Script:
        """Binds a voice to a character."""
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        char = next((c for c in script.characters if c.id == char_id), None)
        if not char:
            raise ValueError("Character not found")

        char.voice_id = voice_id
        char.voice_name = voice_name
        self._save_data()
        return script

    def get_script(self, script_id: str) -> Optional[Script]:
        return self.scripts.get(script_id)

    def _select_variant_in_asset(self, image_asset: Any, variant_id: str) -> Any:
        """Helper to select a variant in an ImageAsset. Returns the selected variant if found."""
        if not image_asset or not image_asset.variants:
            return None

        for variant in image_asset.variants:
            if variant.id == variant_id:
                image_asset.selected_id = variant_id
                return variant
        return None

    def _delete_variant_in_asset_unit(self, unit: Any, variant_id: str) -> bool:
        if not unit or not getattr(unit, "image_variants", None):
            return False
        before = len(unit.image_variants)
        unit.image_variants = [v for v in unit.image_variants if v.id != variant_id]
        if len(unit.image_variants) < before:
            if getattr(unit, "selected_image_id", None) == variant_id:
                unit.selected_image_id = (
                    unit.image_variants[-1].id if unit.image_variants else None
                )
            return True
        return False

    def _clear_character_media_fallbacks(self, asset: Any) -> None:
        """When the R2V reference sheet is emptied, legacy media fields must be
        cleared too — otherwise the card keeps rendering an old full-body /
        avatar fallback after the user deleted every candidate image."""
        for attr in (
            "image_url",
            "avatar_url",
            "full_body_image_url",
            "three_view_image_url",
            "headshot_image_url",
        ):
            if hasattr(asset, attr):
                setattr(asset, attr, None)
        for attr in (
            "full_body",
            "three_views",
            "head_shot",
            "full_body_asset",
            "three_view_asset",
            "headshot_asset",
        ):
            unit = getattr(asset, attr, None)
            if unit is None:
                continue
            if hasattr(unit, "image_variants"):
                unit.image_variants = []
                unit.selected_image_id = None
            elif hasattr(unit, "variants"):
                unit.variants = []
                unit.selected_id = None

    def _delete_variant_in_asset(self, image_asset: Any, variant_id: str) -> bool:
        """Helper to delete a variant in an ImageAsset. Returns True if found and deleted."""
        if not image_asset or not image_asset.variants:
            return False

        initial_len = len(image_asset.variants)
        image_asset.variants = [v for v in image_asset.variants if v.id != variant_id]

        if len(image_asset.variants) < initial_len:
            # If we deleted the selected one, select the last one or None
            if image_asset.selected_id == variant_id:
                if image_asset.variants:
                    image_asset.selected_id = image_asset.variants[-1].id
                else:
                    image_asset.selected_id = None
            return True
        return False

    def select_asset_variant(
        self,
        script_id: str,
        asset_id: str,
        asset_type: str,
        variant_id: str,
        generation_type: str = None,
    ) -> Script:
        """Selects a specific variant for an asset."""
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        target_asset = None
        asset_is_series_level = False
        if asset_type == "character":
            target_asset = next(
                (c for c in script.characters if c.id == asset_id), None
            )
            # Fallback to parent series for series-level characters.
            if not target_asset and script.series_id:
                series = self.series_store.get(script.series_id)
                if series:
                    target_asset = next(
                        (c for c in series.characters if c.id == asset_id), None
                    )
                    if target_asset:
                        asset_is_series_level = True
            if target_asset:
                # If generation_type is specified, only select from that specific asset
                if generation_type == "full_body":
                    variant = self._select_variant_in_asset(
                        target_asset.full_body_asset, variant_id
                    )
                    if variant:
                        target_asset.full_body_image_url = variant.url
                        target_asset.image_url = variant.url  # Legacy sync
                elif generation_type == "three_view":
                    variant = self._select_variant_in_asset(
                        target_asset.three_view_asset, variant_id
                    )
                    if variant:
                        target_asset.three_view_image_url = variant.url
                elif generation_type == "headshot":
                    variant = self._select_variant_in_asset(
                        target_asset.headshot_asset, variant_id
                    )
                    if variant:
                        target_asset.headshot_image_url = variant.url
                        target_asset.avatar_url = variant.url  # Sync avatar
                elif generation_type == "reference_sheet":
                    # R2V v2: reference_sheet is the canonical asset unit for
                    # the CastWorkbench flow. Selecting a variant here updates
                    # selected_image_id + legacy image_url so the rest of the
                    # app (storyboard reference, etc.) sees the pick.
                    variant = self._select_variant_in_asset(
                        getattr(target_asset, "reference_sheet", None), variant_id
                    )
                    if variant:
                        if target_asset.reference_sheet:
                            target_asset.reference_sheet.selected_image_id = variant.id
                        target_asset.image_url = variant.url
                else:
                    # Legacy fallback: search all assets (for backward compatibility)
                    variant = self._select_variant_in_asset(
                        target_asset.full_body_asset, variant_id
                    )
                    if variant:
                        target_asset.full_body_image_url = variant.url
                        target_asset.image_url = variant.url

                    if not variant:
                        variant = self._select_variant_in_asset(
                            target_asset.three_view_asset, variant_id
                        )
                        if variant:
                            target_asset.three_view_image_url = variant.url

                    if not variant:
                        variant = self._select_variant_in_asset(
                            target_asset.headshot_asset, variant_id
                        )
                        if variant:
                            target_asset.headshot_image_url = variant.url
                            target_asset.avatar_url = variant.url

        elif asset_type == "scene":
            target_asset = next((s for s in script.scenes if s.id == asset_id), None)
            if not target_asset and script.series_id:
                series = self.series_store.get(script.series_id)
                if series:
                    target_asset = next(
                        (s for s in series.scenes if s.id == asset_id), None
                    )
                    if target_asset:
                        asset_is_series_level = True
            if target_asset:
                variant = self._select_variant_in_asset(
                    target_asset.image_asset, variant_id
                )
                if variant:
                    target_asset.image_url = variant.url

        elif asset_type == "prop":
            target_asset = next((p for p in script.props if p.id == asset_id), None)
            if not target_asset and script.series_id:
                series = self.series_store.get(script.series_id)
                if series:
                    target_asset = next(
                        (p for p in series.props if p.id == asset_id), None
                    )
                    if target_asset:
                        asset_is_series_level = True
            if target_asset:
                variant = self._select_variant_in_asset(
                    target_asset.image_asset, variant_id
                )
                if variant:
                    target_asset.image_url = variant.url

        elif asset_type == "storyboard_frame":
            target_asset = next((f for f in script.frames if f.id == asset_id), None)
            if target_asset:
                # Check rendered_image_asset
                variant = self._select_variant_in_asset(
                    target_asset.rendered_image_asset, variant_id
                )
                if variant:
                    target_asset.rendered_image_url = variant.url
                    target_asset.image_url = variant.url  # Main image is rendered one

                # Also check image_asset (sketch)?
                if not variant:
                    variant = self._select_variant_in_asset(
                        target_asset.image_asset, variant_id
                    )
                    # If sketch, maybe don't update main image_url if rendered exists?
                    # For now, let's assume we only select rendered variants for frames usually.

        self._save_data()
        if asset_is_series_level:
            self._save_series_data()
        return script

    def delete_asset_variant(
        self, script_id: str, asset_id: str, asset_type: str, variant_id: str
    ) -> Script:
        """Deletes a specific variant from an asset."""
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        target_asset = None
        if asset_type == "character":
            target_asset = next(
                (c for c in script.characters if c.id == asset_id), None
            )
            if target_asset:
                if self._delete_variant_in_asset_unit(
                    target_asset.reference_sheet, variant_id
                ):
                    ref_sheet = target_asset.reference_sheet
                    if not ref_sheet.image_variants:
                        self._clear_character_media_fallbacks(target_asset)
                    else:
                        selected = next(
                            (
                                v
                                for v in ref_sheet.image_variants
                                if v.id == ref_sheet.selected_image_id
                            ),
                            ref_sheet.image_variants[0],
                        )
                        target_asset.image_url = selected.url if selected else None
                elif self._delete_variant_in_asset(
                    target_asset.full_body_asset, variant_id
                ):
                    # Sync legacy if needed
                    if target_asset.full_body_asset.selected_id:
                        selected = next(
                            (
                                v
                                for v in target_asset.full_body_asset.variants
                                if v.id == target_asset.full_body_asset.selected_id
                            ),
                            None,
                        )
                        target_asset.image_url = selected.url if selected else None
                    else:
                        target_asset.image_url = None

                elif self._delete_variant_in_asset(
                    target_asset.three_view_asset, variant_id
                ):
                    if target_asset.three_view_asset.selected_id:
                        selected = next(
                            (
                                v
                                for v in target_asset.three_view_asset.variants
                                if v.id == target_asset.three_view_asset.selected_id
                            ),
                            None,
                        )
                        target_asset.three_view_image_url = (
                            selected.url if selected else None
                        )
                    else:
                        target_asset.three_view_image_url = None

                elif self._delete_variant_in_asset(
                    target_asset.headshot_asset, variant_id
                ):
                    if target_asset.headshot_asset.selected_id:
                        selected = next(
                            (
                                v
                                for v in target_asset.headshot_asset.variants
                                if v.id == target_asset.headshot_asset.selected_id
                            ),
                            None,
                        )
                        target_asset.headshot_image_url = (
                            selected.url if selected else None
                        )
                    else:
                        target_asset.headshot_image_url = None

        elif asset_type == "scene":
            target_asset = next((s for s in script.scenes if s.id == asset_id), None)
            if target_asset and self._delete_variant_in_asset(
                target_asset.image_asset, variant_id
            ):
                if target_asset.image_asset.selected_id:
                    selected = next(
                        (
                            v
                            for v in target_asset.image_asset.variants
                            if v.id == target_asset.image_asset.selected_id
                        ),
                        None,
                    )
                    target_asset.image_url = selected.url if selected else None
                else:
                    target_asset.image_url = None

        elif asset_type == "prop":
            target_asset = next((p for p in script.props if p.id == asset_id), None)
            if target_asset and self._delete_variant_in_asset(
                target_asset.image_asset, variant_id
            ):
                if target_asset.image_asset.selected_id:
                    selected = next(
                        (
                            v
                            for v in target_asset.image_asset.variants
                            if v.id == target_asset.image_asset.selected_id
                        ),
                        None,
                    )
                    target_asset.image_url = selected.url if selected else None
                else:
                    target_asset.image_url = None

        elif asset_type == "storyboard_frame":
            target_asset = next((f for f in script.frames if f.id == asset_id), None)
            if target_asset:
                if self._delete_variant_in_asset(
                    target_asset.rendered_image_asset, variant_id
                ):
                    if target_asset.rendered_image_asset.selected_id:
                        selected = next(
                            (
                                v
                                for v in target_asset.rendered_image_asset.variants
                                if v.id == target_asset.rendered_image_asset.selected_id
                            ),
                            None,
                        )
                        target_asset.rendered_image_url = (
                            selected.url if selected else None
                        )
                        target_asset.image_url = selected.url if selected else None
                    else:
                        target_asset.rendered_image_url = None
                        # Don't clear image_url if it might fall back to sketch?
                        # For now, clear it if rendered is cleared.
                        target_asset.image_url = None

        self._save_data()
        return script

    def update_model_settings(
        self,
        script_id: str,
        t2i_model: str = None,
        i2i_model: str = None,
        i2v_model: str = None,
        r2v_model: str = None,
        character_aspect_ratio: str = None,
        scene_aspect_ratio: str = None,
        prop_aspect_ratio: str = None,
        storyboard_aspect_ratio: str = None,
        image_model: str = None,
    ) -> Script:
        """Updates the model settings for a script."""
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        if t2i_model:
            script.model_settings.t2i_model = t2i_model
        if i2i_model:
            script.model_settings.i2i_model = i2i_model
        if i2v_model:
            script.model_settings.i2v_model = i2v_model
        if r2v_model:
            script.model_settings.r2v_model = r2v_model
        if image_model:
            script.model_settings.image_model = image_model
        if character_aspect_ratio:
            script.model_settings.character_aspect_ratio = character_aspect_ratio
        if scene_aspect_ratio:
            script.model_settings.scene_aspect_ratio = scene_aspect_ratio
        if prop_aspect_ratio:
            script.model_settings.prop_aspect_ratio = prop_aspect_ratio
        if storyboard_aspect_ratio:
            script.model_settings.storyboard_aspect_ratio = storyboard_aspect_ratio

        self._save_data()
        return script

    def _set_variant_favorite(
        self, image_asset: Any, variant_id: str, is_favorited: bool
    ) -> bool:
        """Helper to set favorite status of a variant. Returns True if found."""
        if not image_asset or not image_asset.variants:
            return False
        for v in image_asset.variants:
            if v.id == variant_id:
                v.is_favorited = is_favorited
                return True
        return False

    def toggle_variant_favorite(
        self,
        script_id: str,
        asset_id: str,
        asset_type: str,
        variant_id: str,
        is_favorited: bool,
        generation_type: str = None,
    ) -> Script:
        """Toggles the favorite status of a variant."""
        script = self.scripts.get(script_id)
        if not script:
            raise ValueError("Script not found")

        found = False
        if asset_type == "character":
            target_asset = next(
                (c for c in script.characters if c.id == asset_id), None
            )
            if target_asset:
                if generation_type == "full_body":
                    found = self._set_variant_favorite(
                        target_asset.full_body_asset, variant_id, is_favorited
                    )
                elif generation_type == "three_view":
                    found = self._set_variant_favorite(
                        target_asset.three_view_asset, variant_id, is_favorited
                    )
                elif generation_type == "headshot":
                    found = self._set_variant_favorite(
                        target_asset.headshot_asset, variant_id, is_favorited
                    )
                else:
                    # Try all character assets
                    found = (
                        self._set_variant_favorite(
                            target_asset.full_body_asset, variant_id, is_favorited
                        )
                        or self._set_variant_favorite(
                            target_asset.three_view_asset, variant_id, is_favorited
                        )
                        or self._set_variant_favorite(
                            target_asset.headshot_asset, variant_id, is_favorited
                        )
                    )

        elif asset_type == "scene":
            target_asset = next((s for s in script.scenes if s.id == asset_id), None)
            if target_asset:
                found = self._set_variant_favorite(
                    target_asset.image_asset, variant_id, is_favorited
                )

        elif asset_type == "prop":
            target_asset = next((p for p in script.props if p.id == asset_id), None)
            if target_asset:
                found = self._set_variant_favorite(
                    target_asset.image_asset, variant_id, is_favorited
                )

        elif asset_type == "storyboard_frame":
            target_asset = next((f for f in script.frames if f.id == asset_id), None)
            if target_asset:
                found = self._set_variant_favorite(
                    target_asset.rendered_image_asset, variant_id, is_favorited
                ) or self._set_variant_favorite(
                    target_asset.image_asset, variant_id, is_favorited
                )

        if not found:
            raise ValueError(f"Variant {variant_id} not found")

        self._save_data()
        return script

    # ============================================================
    # Series Storage & CRUD
    # ============================================================

    def _load_series_data(self) -> Dict[str, Series]:
        if not os.path.exists(self.series_data_file):
            return {}
        try:
            with open(self.series_data_file, "r") as f:
                data = json.load(f)
                return {k: Series(**v) for k, v in data.items()}
        except Exception as e:
            logger.error(f"Failed to load series data: {e}")
            return {}

    def _save_series_data_unlocked(self):
        """Save series data without acquiring the lock (caller must hold self._save_lock)."""
        try:
            os.makedirs(os.path.dirname(self.series_data_file) or ".", exist_ok=True)
            with open(self.series_data_file, "w") as f:
                json.dump(
                    {k: v.model_dump() for k, v in self.series_store.items()},
                    f,
                    indent=2,
                )
        except Exception as e:
            logger.error(f"Failed to save series data: {e}")

    def _save_series_data(self):
        """Save series data with thread lock."""
        with self._save_lock:
            self._save_series_data_unlocked()

    # ============================================================
    # Global Asset Library Storage (project-independent shared pool)
    # ============================================================

    def _load_library_data(self) -> GlobalAssetLibrary:
        if not os.path.exists(self.library_data_file):
            return GlobalAssetLibrary()
        try:
            with open(self.library_data_file, "r") as f:
                data = json.load(f)
                return GlobalAssetLibrary(**data)
        except Exception as e:
            logger.error(f"Failed to load library data: {e}")
            return GlobalAssetLibrary()

    def _save_library_data_unlocked(self):
        """Save global library data without acquiring the lock (caller must hold self._save_lock)."""
        try:
            os.makedirs(os.path.dirname(self.library_data_file) or ".", exist_ok=True)
            with open(self.library_data_file, "w") as f:
                json.dump(self.library_store.model_dump(), f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save library data: {e}")

    def _save_library_data(self):
        """Save global library data with thread lock."""
        with self._save_lock:
            self._save_library_data_unlocked()

    # ------------------------------------------------------------------
    # Global Asset Library — CRUD + feed channels (LumenX Core shared pool)
    # ------------------------------------------------------------------
    # These methods are the single source of truth for mutating the
    # project-independent library. Both the /library/assets endpoints and
    # the Playground "录入资产库" flow call them, so the wiring stays
    # consistent. The library is curated/opt-in (anti-bloat): nothing is
    # auto-ingested here.

    def _library_list_for_type(self, asset_type: str) -> List:
        """Return the live list backing the given asset type in the global
        library (so callers can append/iterate). Raises on unknown type."""
        if asset_type == "character":
            return self.library_store.characters
        elif asset_type == "scene":
            return self.library_store.scenes
        elif asset_type == "prop":
            return self.library_store.props
        raise ValueError(f"Invalid asset type: {asset_type}")

    def _find_library_asset(self, asset_type: str, asset_id: str):
        """Locate a global library asset by (type, id). Raises ValueError
        when the type is invalid or the id is absent."""
        target_list = self._library_list_for_type(asset_type)
        asset = next((a for a in target_list if a.id == asset_id), None)
        if asset is None:
            raise ValueError(
                f"Asset {asset_id} of type {asset_type} not found in library"
            )
        return asset

    def list_library_assets(self) -> GlobalAssetLibrary:
        """Return the global shared asset pool container (characters /
        scenes / props). Mirrors get_series for the library scope."""
        return self.library_store

    def create_library_asset(self, asset_type: str, payload: Dict[str, Any]):
        """Create a new global library asset of `asset_type`
        ("character" | "scene" | "prop") from a plain payload dict, persist
        it, and return the created asset object.

        Mirrors the series quick-create endpoints
        (create_series_character/scene/prop) but targets the
        project-independent global pool. Tolerates a partial payload (used
        by the Playground录入 flow, which calls this directly rather than
        through a request model). Recognized payload keys: name,
        description, image_url, persona (characters), voice_id
        (characters)."""
        from .models import Character, Scene, Prop, AssetUnit, ImageVariant, ImageAsset

        with self._save_lock:
            payload = dict(payload or {})
            name = payload.get("name") or "未命名"
            description = payload.get("description") or ""
            image_url = payload.get("image_url")
            image_urls = [
                u for u in (payload.get("image_urls") or []) if isinstance(u, str) and u
            ]
            if image_url and image_url not in image_urls:
                image_urls.insert(0, image_url)
            if asset_type == "character":
                ref_sheet = AssetUnit()
                for u in image_urls:
                    variant = ImageVariant(id=f"img_{uuid.uuid4().hex[:12]}", url=u)
                    ref_sheet.image_variants.append(variant)
                    if ref_sheet.selected_image_id is None:
                        ref_sheet.selected_image_id = variant.id
                asset = Character(
                    id=f"char_{uuid.uuid4().hex[:12]}",
                    name=name,
                    description=description,
                    persona=payload.get("persona") or "",
                    voice_id=payload.get("voice_id"),
                    reference_sheet=ref_sheet,
                    role=payload.get("role") or "配角",
                    disposition=payload.get("disposition"),
                    aliases=payload.get("aliases") or [],
                    clothing=payload.get("clothing"),
                    age=payload.get("age"),
                    gender=payload.get("gender"),
                    prompt_en=payload.get("prompt_en") or "",
                    visual_weight=payload.get("visual_weight") or 3,
                )
            elif asset_type == "scene":
                img_asset = ImageAsset()
                for u in image_urls:
                    v = ImageVariant(id=f"img_{uuid.uuid4().hex[:12]}", url=u)
                    img_asset.variants.append(v)
                    if img_asset.selected_id is None:
                        img_asset.selected_id = v.id
                asset = Scene(
                    id=f"scene_{uuid.uuid4().hex[:12]}",
                    name=name,
                    description=description,
                    image_url=image_urls[0] if image_urls else None,
                    image_asset=img_asset,
                )
            elif asset_type == "prop":
                img_asset = ImageAsset()
                for u in image_urls:
                    v = ImageVariant(id=f"img_{uuid.uuid4().hex[:12]}", url=u)
                    img_asset.variants.append(v)
                    if img_asset.selected_id is None:
                        img_asset.selected_id = v.id
                asset = Prop(
                    id=f"prop_{uuid.uuid4().hex[:12]}",
                    name=name,
                    description=description,
                    image_url=image_urls[0] if image_urls else None,
                    image_asset=img_asset,
                )
            else:
                raise ValueError(f"Invalid asset type: {asset_type}")
            self._library_list_for_type(asset_type).append(asset)
            self._save_library_data_unlocked()
            return asset

    def update_library_asset(
        self, asset_type: str, asset_id: str, patch: Dict[str, Any]
    ):
        """Patch attributes of a global library asset and persist. Mirrors
        update_series_asset_attributes — only sets keys that exist on the
        asset, and never touches id/status (use create/delete to manage
        those)."""
        with self._save_lock:
            asset = self._find_library_asset(asset_type, asset_id)
            patch = dict(patch or {})
            image_url = patch.get("image_url")
            urls = [
                u for u in (patch.get("image_urls") or []) if isinstance(u, str) and u
            ]
            if image_url and image_url not in urls:
                urls.insert(0, image_url)
            append = bool(patch.get("append_images"))
            if urls:
                from .models import AssetUnit, ImageAsset, ImageVariant

                if asset_type == "character":
                    ref_sheet = getattr(asset, "reference_sheet", None) or AssetUnit()
                    variants = list(ref_sheet.image_variants) if append else []
                    existing_urls = {v.url for v in variants}
                    for u in urls:
                        if u in existing_urls:
                            continue
                        v = ImageVariant(id=f"img_{uuid.uuid4().hex[:12]}", url=u)
                        variants.append(v)
                        existing_urls.add(u)
                    ref_sheet.image_variants = variants
                    if ref_sheet.selected_image_id is None and variants:
                        ref_sheet.selected_image_id = variants[0].id
                    asset.reference_sheet = ref_sheet
                else:
                    img_asset = getattr(asset, "image_asset", None) or ImageAsset()
                    variants = list(img_asset.variants) if append else []
                    existing_urls = {v.url for v in variants}
                    for u in urls:
                        if u in existing_urls:
                            continue
                        v = ImageVariant(id=f"img_{uuid.uuid4().hex[:12]}", url=u)
                        variants.append(v)
                        existing_urls.add(u)
                    img_asset.variants = variants
                    if img_asset.selected_id is None and variants:
                        img_asset.selected_id = variants[0].id
                    asset.image_asset = img_asset
                asset.image_url = urls[0]
            for key, value in patch.items():
                if hasattr(asset, key) and key not in (
                    "id",
                    "status",
                    "image_urls",
                    "append_images",
                ):
                    setattr(asset, key, value)
            self._save_library_data_unlocked()
            return asset

    def delete_library_asset_variant(
        self, asset_type: str, asset_id: str, variant_id: str
    ):
        """Remove a single generated variant from a global library asset."""
        with self._save_lock:
            asset = self._find_library_asset(asset_type, asset_id)
            if asset_type == "character":
                ref_sheet = getattr(asset, "reference_sheet", None)
                variants = list(getattr(ref_sheet, "image_variants", []) or [])
                kept = [v for v in variants if v.id != variant_id]
                if len(kept) == len(variants):
                    raise ValueError("Variant not found")
                ref_sheet.image_variants = kept
                if getattr(ref_sheet, "selected_image_id", None) == variant_id:
                    ref_sheet.selected_image_id = kept[0].id if kept else None
                asset.reference_sheet = ref_sheet
                selected = next(
                    (v for v in kept if v.id == ref_sheet.selected_image_id),
                    kept[0] if kept else None,
                )
            else:
                img_asset = getattr(asset, "image_asset", None)
                variants = list(getattr(img_asset, "variants", []) or [])
                kept = [v for v in variants if v.id != variant_id]
                if len(kept) == len(variants):
                    raise ValueError("Variant not found")
                img_asset.variants = kept
                if getattr(img_asset, "selected_id", None) == variant_id:
                    img_asset.selected_id = kept[0].id if kept else None
                asset.image_asset = img_asset
                selected = next(
                    (v for v in kept if v.id == img_asset.selected_id),
                    kept[0] if kept else None,
                )
            asset.image_url = selected.url if selected else None
            if asset_type == "character" and not kept:
                self._clear_character_media_fallbacks(asset)
            self._save_library_data_unlocked()
            return asset

    def _scan_library_asset_references(
        self, asset_type: str, asset_id: str
    ) -> List[Dict[str, Any]]:
        """Find every storyboard frame (across all projects and series) that
        references the given asset id through the type-appropriate field:
        scene -> frame.scene_id, character -> frame.character_ids,
        prop -> frame.prop_ids. Returns a list of referrer descriptors
        (empty when nothing references it). Used by delete_library_asset for
        design Q2 reference integrity.

        Note: Series currently hold no frames of their own (their frames live
        in episode Scripts, which are in self.scripts), so the series loop is
        a defensive no-op today via getattr — kept so the scan stays correct
        if Series ever gains a frames list."""
        references: List[Dict[str, Any]] = []

        def _frame_hits(frame) -> bool:
            if asset_type == "scene":
                return getattr(frame, "scene_id", None) == asset_id
            if asset_type == "character":
                return asset_id in (getattr(frame, "character_ids", None) or [])
            if asset_type == "prop":
                return asset_id in (getattr(frame, "prop_ids", None) or [])
            return False

        def _scan(owner_kind: str, owner_id: str, owner, frames) -> None:
            for frame in frames or []:
                if _frame_hits(frame):
                    references.append(
                        {
                            "owner_kind": owner_kind,
                            "owner_id": owner_id,
                            "owner_title": getattr(owner, "title", None),
                            "frame_id": getattr(frame, "id", None),
                        }
                    )

        for sid, script in (getattr(self, "scripts", {}) or {}).items():
            _scan("project", sid, script, getattr(script, "frames", None))
        for sid, series in (getattr(self, "series_store", {}) or {}).items():
            _scan("series", sid, series, getattr(series, "frames", None))
        return references

    def delete_library_asset(
        self, asset_type: str, asset_id: str, force: bool = False
    ) -> None:
        """Hard-delete a global library asset.

        Design Q2 (reference integrity): unless ``force`` is True, scan all
        project/series storyboard frames first; if any still reference this
        asset (scene_id / character_ids / prop_ids) the delete is refused via
        ``LibraryAssetInUseError`` (API maps to HTTP 409 and lists referrers).
        With ``force=True`` the asset is removed anyway, leaving those frame
        references dangling (the asset resolver simply drops the unknown id).

        Raises ValueError when the asset (or asset type) is absent — this is
        checked BEFORE the reference scan so a missing id still maps to 404."""
        with self._save_lock:
            target_list = self._library_list_for_type(asset_type)
            if not any(a.id == asset_id for a in target_list):
                raise ValueError(
                    f"Asset {asset_id} of type {asset_type} not found in library"
                )
            if not force:
                refs = self._scan_library_asset_references(asset_type, asset_id)
                if refs:
                    raise LibraryAssetInUseError(asset_type, asset_id, refs)
            kept = [a for a in target_list if a.id != asset_id]
            if asset_type == "character":
                self.library_store.characters = kept
            elif asset_type == "scene":
                self.library_store.scenes = kept
            else:  # prop
                self.library_store.props = kept
            self._save_library_data_unlocked()

    def promote_asset_to_library(
        self, source_kind: str, source_id: str, asset_type: str, asset_id: str
    ):
        """Deep-copy an asset from a Project (episode) or Series into the
        global library with a fresh id, persist, and return the new asset.

        Reuses the import_assets_from_series deepcopy + new-uuid pattern.
        The source asset is left intact (D1 活引用: promotion is additive;
        fork-on-use of the original is a documented follow-up, design Q3).
        `source_kind` ∈ {"project", "series"}."""
        import copy

        if asset_type not in ("character", "scene", "prop"):
            raise ValueError(f"Invalid asset type: {asset_type}")
        with self._save_lock:
            if source_kind == "series":
                container = self.series_store.get(source_id)
                if not container:
                    raise ValueError("Source series not found")
            elif source_kind == "project":
                container = self.scripts.get(source_id)
                if not container:
                    raise ValueError("Source project not found")
            else:
                raise ValueError(f"Invalid source kind: {source_kind}")

            if asset_type == "character":
                src_list = container.characters
            elif asset_type == "scene":
                src_list = container.scenes
            else:  # prop
                src_list = container.props
            source_asset = next((a for a in src_list if a.id == asset_id), None)
            if source_asset is None:
                raise ValueError(
                    f"Asset {asset_id} of type {asset_type} not found in {source_kind} {source_id}"
                )

            new_asset = copy.deepcopy(source_asset)
            new_asset.id = str(uuid.uuid4())
            self._library_list_for_type(asset_type).append(new_asset)
            self._save_library_data_unlocked()
            return new_asset

    def fork_library_asset_to_project(
        self, script_id: str, asset_type: str, library_asset_id: str
    ):
        """Deep-copy a *global library* asset into a project's local asset list
        with a fresh id, persist the project, and return the new (now
        project-owned) asset.

        This is the inverse direction of promote_asset_to_library and the
        "按需 fork" of design Q3: under D1 活引用 semantics a project references
        shared library assets live; forking materializes an independent,
        editable local copy so subsequent edits no longer touch the shared
        original. The source library asset is left intact (additive).

        Raises ValueError when the project, asset type, or library asset is
        absent. ``asset_type`` ∈ {"character", "scene", "prop"}."""
        import copy

        if asset_type not in ("character", "scene", "prop"):
            raise ValueError(f"Invalid asset type: {asset_type}")
        with self._save_lock:
            script = self.scripts.get(script_id)
            if not script:
                raise ValueError(f"Project not found: {script_id}")
            # _find_library_asset raises ValueError when the id/type is absent.
            source_asset = self._find_library_asset(asset_type, library_asset_id)
            new_asset = copy.deepcopy(source_asset)
            prefix = {"character": "char", "scene": "scene", "prop": "prop"}[asset_type]
            new_asset.id = f"{prefix}_{uuid.uuid4().hex[:12]}"
            if asset_type == "character":
                script.characters.append(new_asset)
            elif asset_type == "scene":
                script.scenes.append(new_asset)
            else:  # prop
                script.props.append(new_asset)
            script.updated_at = time.time()
            self._save_data()
            return new_asset

    @staticmethod
    def _normalize_series_title(title: str) -> str:
        return (title or "").strip().casefold()

    def _ensure_unique_series_title(
        self, title: str, exclude_id: Optional[str] = None
    ) -> None:
        """Reject a Series title that another Series already uses.

        Comparison is case-insensitive and whitespace-trimmed so that
        "凡人修仙传" and " 凡人修仙传 " are treated as the same name.
        """
        normalized = self._normalize_series_title(title)
        if not normalized:
            return
        for existing in self.series_store.values():
            if existing.id == exclude_id:
                continue
            if self._normalize_series_title(existing.title) == normalized:
                raise DuplicateSeriesTitleError(title.strip())

    def create_series(
        self,
        title: str,
        description: str = "",
        workflow_mode: str = "i2v_legacy",
        content_mode: str = "scripted",
        default_generation_mode: str = "r2v",
    ) -> Series:
        """Create a new Series."""
        with self._save_lock:
            self._ensure_unique_series_title(title)
            series = Series(
                id=str(uuid.uuid4()),
                title=title,
                description=description,
                workflow_mode=workflow_mode,
                content_mode=content_mode,
                default_generation_mode=default_generation_mode,
                art_direction=ArtDirection(
                    selected_style_id="guofeng_manhua_2d",
                    style_config={
                        "id": "guofeng_manhua_2d",
                        "category": "custom",
                        "name": "国漫2D · 修仙漫画",
                        "name_zh": "国漫2D · 修仙漫画",
                        "subtitle_zh": "2D漫画分镜 · 宏大仙界 · 法术特效",
                        "description": "2D 国漫/漫画分镜风：赛璐璐上色、清晰线稿、宏大仙界与法术特效。",
                        "best_for": ["仙侠", "剧情", "宏大场景", "法术"],
                        "avoid_for": ["3D写实", "现代"],
                        "positive_prompt": "Chinese manhua 2D illustration, cel shading, clean line art, grand xianxia immortal realm, floating mountains, celestial palaces, glowing spell arrays, talismans, spirit qi, dramatic lighting, detailed background, high quality",
                        "negative_prompt": "3D CG, photorealistic, western fantasy, modern, modern road, asphalt, car, concrete, plastic, low quality, blurry, text, watermark",
                    },
                    custom_styles=[],
                    ai_recommendations=[],
                ),
                created_at=time.time(),
                updated_at=time.time(),
            )
            try:
                import json as _json

                series.world_bible = _json.loads(
                    open("data/world_bible.json", encoding="utf-8").read()
                )
            except Exception:
                pass
            self.series_store[series.id] = series
            self._save_series_data_unlocked()
            return series

    def get_series(self, series_id: str) -> Optional[Series]:
        return self.series_store.get(series_id)

    def list_series(self) -> List[Series]:
        return list(self.series_store.values())

    def update_series(self, series_id: str, updates: Dict[str, Any]) -> Series:
        """Update Series fields (title, description, etc.)."""
        with self._save_lock:
            series = self.series_store.get(series_id)
            if not series:
                raise ValueError("Series not found")
            new_title = updates.get("title")
            if isinstance(new_title, str):
                self._ensure_unique_series_title(new_title, exclude_id=series_id)
            for key, value in updates.items():
                if hasattr(series, key) and key not in (
                    "id",
                    "created_at",
                    "episode_ids",
                ):
                    if key == "art_direction" and isinstance(value, dict):
                        value = ArtDirection(**value)
                    setattr(series, key, value)
            series.updated_at = time.time()
            self.series_store[series_id] = series
            # Workflow switches must apply to existing episodes too — the
            # episode view reads its own workflow_mode, not the series'. Keep
            # the series as the source of truth and propagate on change.
            propagate = {
                k: updates[k]
                for k in ("workflow_mode", "default_generation_mode")
                if k in updates and hasattr(series, k)
            }
            if propagate:
                for ep_id in series.episode_ids:
                    episode = self.scripts.get(ep_id)
                    if not episode:
                        continue
                    for key, value in propagate.items():
                        if hasattr(episode, key):
                            setattr(episode, key, value)
                    episode.updated_at = time.time()
            self._save_series_data_unlocked()
            if propagate:
                self._save_data()
            return series

    def delete_series(self, series_id: str) -> None:
        """Delete a Series and disassociate its episodes."""
        with self._save_lock:
            series = self.series_store.get(series_id)
            if not series:
                raise ValueError("Series not found")
            # Disassociate episodes
            for ep_id in series.episode_ids:
                script = self.scripts.get(ep_id)
                if script:
                    script.series_id = None
                    script.episode_number = None
            self._save_data()
            del self.series_store[series_id]
            self._save_series_data_unlocked()

    def add_episode_to_series(
        self, series_id: str, script_id: str, episode_number: Optional[int] = None
    ) -> Series:
        """Add an existing Script/Project as an Episode to a Series."""
        with self._save_lock:
            series = self.series_store.get(series_id)
            if not series:
                raise ValueError("Series not found")
            script = self.scripts.get(script_id)
            if not script:
                raise ValueError("Script not found")
            # If script already belongs to another series, remove it from the old one
            if script.series_id and script.series_id != series_id:
                old_series = self.series_store.get(script.series_id)
                if old_series and script_id in old_series.episode_ids:
                    old_series.episode_ids.remove(script_id)
            if script_id not in series.episode_ids:
                series.episode_ids.append(script_id)
            script.series_id = series_id
            script.episode_number = episode_number or len(series.episode_ids)
            series.updated_at = time.time()
            self._save_data()
            self._save_series_data_unlocked()
            return series

    def remove_episode_from_series(self, series_id: str, script_id: str) -> Series:
        """Remove an Episode from a Series (does not delete the project)."""
        with self._save_lock:
            series = self.series_store.get(series_id)
            if not series:
                raise ValueError("Series not found")
            if script_id in series.episode_ids:
                series.episode_ids.remove(script_id)
            script = self.scripts.get(script_id)
            if script:
                script.series_id = None
                script.episode_number = None
            series.updated_at = time.time()
            self._save_data()
            self._save_series_data_unlocked()
            return series

    # ─────────────────────────────────────────────────────────────
    # PR-3h/i · Custom voice (clone + design) management
    # Per Q16.1: series-level pool. Episodes / characters in the series
    # share access via VoicePickerModal's 我的复刻 / 我的设计 tabs.
    # ─────────────────────────────────────────────────────────────

    def create_voice_clone(
        self,
        series_id: str,
        audio_url: str,
        label: str,
        target_model: str = "cosyvoice-v3.5-plus",
    ) -> "CustomVoice":
        """Clone a voice from a reference audio URL via dashscope customization.

        Calls /services/audio/tts/customization with model='voice-enrollment'
        action='create_voice'. Persists the returned voice_id under
        series.custom_voices[]. Returns the CustomVoice entry.

        Per doc: audio must be ≤10MB, MP3/WAV/M4A, ≥16kHz, 10-20s recommended.
        Frontend should pre-validate before calling.
        """
        import requests
        from .models import CustomVoice  # local import to avoid circular

        with self._save_lock:
            series = self.series_store.get(series_id)
            if not series:
                raise ValueError(f"Series not found: {series_id}")

            api_key = os.getenv("DASHSCOPE_API_KEY")
            if not api_key:
                raise RuntimeError("DASHSCOPE_API_KEY not configured")

            # Dashscope customization endpoint (Beijing region; intl uses
            # dashscope-intl URL — TODO when LumenX supports intl deployment)
            url = (
                "https://dashscope.aliyuncs.com/api/v1/services/audio/tts/customization"
            )
            payload = {
                "model": "voice-enrollment",
                "input": {
                    "action": "create_voice",
                    "target_model": target_model,
                    "prefix": label[:20],  # API has prefix length limit
                    "url": audio_url,
                },
            }
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }

            logger.info(
                f"[voice/clone] creating voice for series={series_id} label='{label}' target={target_model}"
            )
            resp = requests.post(url, json=payload, headers=headers, timeout=60)
            if resp.status_code != 200:
                logger.error(
                    f"[voice/clone] dashscope error {resp.status_code}: {resp.text[:500]}"
                )
                raise RuntimeError(
                    f"Voice clone failed: HTTP {resp.status_code} — {resp.text[:200]}"
                )

            data = resp.json()
            # Per doc shape: output.voice (CosyVoice) or output.voice_id (Qwen-TTS)
            voice_id = (
                data.get("output", {}).get("voice")
                or data.get("output", {}).get("voice_id")
                or data.get("voice")
            )
            if not voice_id:
                logger.error(f"[voice/clone] no voice_id in response: {data}")
                raise RuntimeError(
                    f"Voice clone succeeded but voice_id missing in response: {data}"
                )

            custom = CustomVoice(
                id=str(voice_id),
                label=label,
                origin="clone",
                target_model=target_model,
                family="cosyvoice",  # PR-3h hardcodes CosyVoice clone target
                source_audio_url=audio_url,
            )
            if series.custom_voices is None:
                series.custom_voices = []
            series.custom_voices.append(custom)
            series.updated_at = time.time()
            self._save_series_data_unlocked()
            logger.info(
                f"[voice/clone] success voice_id={voice_id} stored on series={series_id}"
            )
            return custom

    def list_custom_voices(self, series_id: str) -> List["CustomVoice"]:
        """Return all custom voices in a series (clones + designs).
        Empty list if series has none or doesn't exist."""
        series = self.series_store.get(series_id)
        if not series:
            return []
        return list(series.custom_voices or [])

    def delete_custom_voice(self, series_id: str, voice_id: str) -> bool:
        """Remove a custom voice entry. Returns True if removed, False if
        not found. Note: does NOT call dashscope to delete the underlying
        voice (the platform allows re-use for 24h; cleanup is best-effort)."""
        with self._save_lock:
            series = self.series_store.get(series_id)
            if not series or not series.custom_voices:
                return False
            before = len(series.custom_voices)
            series.custom_voices = [v for v in series.custom_voices if v.id != voice_id]
            removed = before != len(series.custom_voices)
            if removed:
                series.updated_at = time.time()
                self._save_series_data_unlocked()
            return removed

    def find_custom_voice(self, voice_id: str) -> Optional["CustomVoice"]:
        """Search all series for a custom voice by voice_id. Used by
        /voice/preview to resolve target_model for cloned/designed voices
        (which aren't in the static TTS_VOICE_REGISTRY)."""
        for series in self.series_store.values():
            for cv in series.custom_voices or []:
                if cv.id == voice_id:
                    return cv
        return None

    # ─────────────────────────────────────────────────────────────
    # PR-3i · Voice design (iterate: prompt → preview → accept)
    # Unlike clone (audio-driven, 1 shot), design is text-driven and
    # users naturally iterate. Each preview mints a new voice on
    # dashscope; we only persist the voice the user explicitly accepts.
    # ─────────────────────────────────────────────────────────────

    def voice_design_preview(
        self,
        voice_prompt: str,
        preview_text: str,
        target_model: str = "cosyvoice-v3.5-plus",
    ) -> Dict[str, Any]:
        """Mint a new design voice via dashscope (preview returned inline).

        Per dashscope contract: create_voice with voice_prompt MUST be paired
        with preview_text in the same call; the API returns both the voice_id
        and a preview audio URL. We download the URL into our cache dir so
        the frontend can play it through the same /files static mount used
        by /voice/preview.

        Does NOT persist; user iterates by re-calling with tweaked params.
        """
        import requests
        import hashlib

        api_key = os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            raise RuntimeError("DASHSCOPE_API_KEY not configured")

        url = "https://dashscope.aliyuncs.com/api/v1/services/audio/tts/customization"
        payload = {
            "model": "voice-enrollment",
            "input": {
                "action": "create_voice",
                "target_model": target_model,
                "prefix": "design",
                "voice_prompt": voice_prompt[:500],
                "preview_text": (preview_text or "你好，这是一段音色测试。")[:200],
            },
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        logger.info(
            f"[voice/design] preview voice_prompt='{voice_prompt[:60]}…' target={target_model}"
        )
        # dashscope voice design has variable latency (10-60s); the customization
        # service occasionally returns its own timeout. Retry once on 5xx/timeout.
        resp = None
        last_err = None
        for attempt in range(2):
            try:
                resp = requests.post(url, json=payload, headers=headers, timeout=120)
                if resp.status_code == 200:
                    break
                last_err = f"HTTP {resp.status_code} — {resp.text[:200]}"
                if resp.status_code < 500 and "Timeout" not in (resp.text or ""):
                    break  # client error, don't retry
                logger.warning(
                    f"[voice/design] attempt {attempt + 1} failed: {last_err}; retrying"
                )
            except requests.RequestException as e:
                last_err = str(e)
                logger.warning(
                    f"[voice/design] attempt {attempt + 1} network error: {e}; retrying"
                )
        if resp is None or resp.status_code != 200:
            logger.error(f"[voice/design] all attempts failed: {last_err}")
            raise RuntimeError(f"Voice design failed: {last_err}")

        data = resp.json()
        output = data.get("output", {}) or {}
        voice_id = output.get("voice") or output.get("voice_id") or data.get("voice")
        remote_preview = (
            output.get("preview_audio")
            or output.get("preview_audio_url")
            or output.get("audio_url")
        )
        if not voice_id:
            logger.error(f"[voice/design] no voice_id in response: {data}")
            raise RuntimeError(f"Voice design API returned no voice_id: {data}")

        voice_id_str = str(voice_id)

        cache_dir = "output/cache/voice_design_preview"
        os.makedirs(cache_dir, exist_ok=True)
        cache_key = hashlib.md5(
            f"{voice_id_str}|{preview_text}".encode("utf-8")
        ).hexdigest()
        cache_path = os.path.join(cache_dir, f"{cache_key}.mp3")

        if remote_preview:
            # Download the dashscope-served preview into our cache.
            try:
                audio_resp = requests.get(remote_preview, timeout=60)
                audio_resp.raise_for_status()
                with open(cache_path, "wb") as f:
                    f.write(audio_resp.content)
            except Exception as e:
                logger.warning(
                    f"[voice/design] preview download failed, falling back to local TTS: {e}"
                )
                remote_preview = None

        if not remote_preview:
            if not self.audio_generator.tts:
                raise RuntimeError("TTS unavailable; cannot synthesize preview")
            self.audio_generator.tts.synthesize(
                text=preview_text,
                output_path=cache_path,
                voice=voice_id_str,
                model_override=target_model,
                family_override="cosyvoice",
            )

        preview_url = f"cache/voice_design_preview/{cache_key}.mp3"
        return {
            "voice_id": voice_id_str,
            "preview_url": preview_url,
            "target_model": target_model,
        }

    def voice_design_save(
        self,
        series_id: str,
        voice_id: str,
        voice_prompt: str,
        label: str,
        target_model: str = "cosyvoice-v3.5-plus",
    ) -> "CustomVoice":
        """Persist a previewed design voice into series.custom_voices[]."""
        from .models import CustomVoice

        with self._save_lock:
            series = self.series_store.get(series_id)
            if not series:
                raise ValueError(f"Series not found: {series_id}")

            existing = next(
                (cv for cv in (series.custom_voices or []) if cv.id == voice_id),
                None,
            )
            if existing:
                logger.info(
                    f"[voice/design] save: voice_id={voice_id} already exists; returning existing"
                )
                return existing

            custom = CustomVoice(
                id=voice_id,
                label=label,
                origin="design",
                target_model=target_model,
                family="cosyvoice",
                voice_prompt=voice_prompt[:500],
            )
            if series.custom_voices is None:
                series.custom_voices = []
            series.custom_voices.append(custom)
            series.updated_at = time.time()
            self._save_series_data_unlocked()
            logger.info(
                f"[voice/design] saved voice_id={voice_id} to series={series_id}"
            )
            return custom

    def translate_character_to_voice_prompt(self, description: str) -> str:
        """LLM helper: convert a character description into a CosyVoice
        voice_prompt suitable for /services/audio/tts/customization.

        The prompt should describe vocal qualities (timbre, pace, age, mood)
        in concise Chinese. CosyVoice voice_prompt cap is 500 chars; we
        target ~120-200 to leave headroom for tone hints.
        """
        from .llm_adapter import LLMAdapter

        adapter = LLMAdapter()
        if not adapter.is_configured:
            raise RuntimeError("LLM adapter not configured (missing DASHSCOPE_API_KEY)")

        system_prompt = (
            "你是一个语音设计师，擅长将角色设定转化为简洁的中文音色描述。"
            "输出要求："
            "1. 只描述音色、语速、年龄、情绪，不要描写外貌或剧情。"
            "2. 用 100-200 字中文，单段无标题，不带引号或多余说明。"
            "3. 重点：性别·年龄·音色质感·语速·气质氛围。"
        )
        user_prompt = f"角色设定：\n{description.strip()[:1000]}\n\n请输出音色描述。"

        text = adapter.chat(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return (text or "").strip()[:500]

    def get_series_episodes(self, series_id: str) -> List[Script]:
        """Get all Episodes belonging to a Series, in order."""
        series = self.series_store.get(series_id)
        if not series:
            raise ValueError("Series not found")
        episodes = []
        for ep_id in series.episode_ids:
            script = self.scripts.get(ep_id)
            if script:
                episodes.append(script)
        return episodes

    def resolve_episode_assets(
        self, episode: Script, series: Optional[Series] = None
    ) -> Dict[str, List]:
        """Merge Episode-local assets with Series shared assets and the
        project-independent global asset library. Priority by ID:
        Episode > Series > Global (local always wins). The global library
        is the lowest layer and applies to every project, with or without
        a parent series. When the global library is empty this behaves
        identically to the previous two-layer (Episode/Series) merge."""
        if not series:
            # Auto-lookup series if episode has series_id
            if episode.series_id:
                series = self.series_store.get(episode.series_id)
        relevant_lib_chars = [
            c
            for c in self.library_store.characters
            if self.library_asset_is_relevant(episode, c, "character")
        ]
        relevant_lib_scenes = [
            s
            for s in self.library_store.scenes
            if self.library_asset_is_relevant(episode, s, "scene")
        ]
        relevant_lib_props = [
            p
            for p in self.library_store.props
            if self.library_asset_is_relevant(episode, p, "prop")
        ]
        if not series:
            # No parent series — episode-local assets sit on top of the
            # relevant global assets only.
            return {
                "characters": self._merge_entity_pools(
                    episode.characters, relevant_lib_chars
                ),
                "scenes": self._merge_entity_pools(episode.scenes, relevant_lib_scenes),
                "props": self._merge_entity_pools(episode.props, relevant_lib_props),
            }
        # Merge by id AND name/alias so a shared asset never appears twice
        # next to an episode-local copy with the same name but a different id.
        merged_characters = self._merge_entity_pools(
            episode.characters, series.characters, relevant_lib_chars
        )
        merged_scenes = self._merge_entity_pools(
            episode.scenes, series.scenes, relevant_lib_scenes
        )
        merged_props = self._merge_entity_pools(
            episode.props, series.props, relevant_lib_props
        )

        return {
            "characters": merged_characters,
            "scenes": merged_scenes,
            "props": merged_props,
        }

    # ============================================================
    # File Import & Episode Splitting
    # ============================================================

    def import_file_and_split(
        self, text: str, suggested_episodes: int = 3
    ) -> List[Dict]:
        """Split text into episodes using LLM. Returns episode preview data."""
        return self.script_processor.split_into_episodes(text, suggested_episodes)

    def create_series_from_import(
        self, title: str, text: str, episodes_data: List[Dict], description: str = ""
    ) -> Dict:
        """Create a Series with Episodes from import data.
        episodes_data: list of dicts with episode_number, title, start_marker, end_marker."""
        # Create the Series (already acquires lock internally)
        series = self.create_series(title, description)

        # Split text into episode chunks based on markers
        episode_texts = self._split_text_by_markers(text, episodes_data)

        with self._save_lock:
            # Create Episode (Script) for each chunk
            created_episodes = []
            for idx, ep_data in enumerate(episodes_data):
                ep_text = episode_texts[idx] if idx < len(episode_texts) else ""
                ep_title = ep_data.get("title", f"第{idx + 1}集")
                episode_number = ep_data.get("episode_number", idx + 1)

                # Create draft script (no LLM analysis yet — user can trigger later)
                script = self.script_processor.create_draft_script(ep_title, ep_text)
                script.series_id = series.id
                script.episode_number = episode_number
                self.scripts[script.id] = script

                series.episode_ids.append(script.id)
                created_episodes.append(
                    {
                        "id": script.id,
                        "title": ep_title,
                        "episode_number": episode_number,
                        "text_length": len(ep_text),
                    }
                )

            self._save_data()
            self._save_series_data_unlocked()

        return {
            "series": series.model_dump(),
            "episodes": created_episodes,
        }

    def _split_text_by_markers(self, text: str, episodes_data: List[Dict]) -> List[str]:
        """Split text into chunks using start/end markers from LLM.
        Searches sequentially to avoid overlapping chunks."""
        chunks = []
        search_from = 0  # Track position to avoid overlap

        for ep in episodes_data:
            start_marker = ep.get("start_marker", "")
            end_marker = ep.get("end_marker", "")

            start_idx = search_from
            end_idx = len(text)

            if start_marker:
                found = text.find(start_marker, search_from)
                if found >= 0:
                    start_idx = found

            if end_marker:
                found = text.find(end_marker, start_idx)
                if found >= 0:
                    end_idx = found + len(end_marker)

            chunks.append(text[start_idx:end_idx])
            search_from = end_idx  # Next episode starts after this one

        # Fallback: if markers produced empty/overlapping chunks, do equal split
        if not chunks or all(len(c.strip()) == 0 for c in chunks):
            chunk_size = max(1, len(text) // len(episodes_data))
            chunks = []
            for i in range(len(episodes_data)):
                start = i * chunk_size
                end = start + chunk_size if i < len(episodes_data) - 1 else len(text)
                chunks.append(text[start:end])

        return chunks

    # ============================================================
    # Series Asset Operations
    # ============================================================

    def _find_series_asset(self, series_id: str, asset_id: str, asset_type: str):
        """Find an asset in a Series. Returns (series, asset) tuple."""
        if asset_type not in ("character", "scene", "prop"):
            raise ValueError(f"Invalid asset type: {asset_type}")
        series = self.series_store.get(series_id)
        if not series:
            raise ValueError("Series not found")
        target_asset = None
        if asset_type == "character":
            target_asset = next(
                (c for c in series.characters if c.id == asset_id), None
            )
        elif asset_type == "scene":
            target_asset = next((s for s in series.scenes if s.id == asset_id), None)
        elif asset_type == "prop":
            target_asset = next((p for p in series.props if p.id == asset_id), None)
        if not target_asset:
            raise ValueError(
                f"Asset {asset_id} of type {asset_type} not found in series"
            )
        return series, target_asset

    def toggle_series_asset_lock(
        self, series_id: str, asset_id: str, asset_type: str
    ) -> Series:
        """Toggle the locked status of a Series asset."""
        with self._save_lock:
            series, target_asset = self._find_series_asset(
                series_id, asset_id, asset_type
            )
            target_asset.locked = not target_asset.locked
            self._save_series_data_unlocked()
            return series

    def toggle_series_asset_starred(
        self, series_id: str, asset_id: str, asset_type: str
    ) -> Series:
        """Toggle the starred (library shortlist) status of a Series asset."""
        with self._save_lock:
            series, target_asset = self._find_series_asset(
                series_id, asset_id, asset_type
            )
            target_asset.starred = not target_asset.starred
            self._save_series_data_unlocked()
            return series

    def _find_series_image_unit(self, target, asset_type: str, variant_id: str):
        """Return (unit, kind) for the unit that owns `variant_id`.

        kind is "asset_unit" (AssetUnit: image_variants/selected_image_id) or
        "image_asset" (ImageAsset: variants/selected_id).
        """
        if asset_type == "character":
            units = [
                target.reference_sheet,
                target.full_body_asset,
                target.three_view_asset,
                target.headshot_asset,
            ]
        else:
            units = [target.image_asset]
        for unit in units:
            if unit is None:
                continue
            if any(
                v.id == variant_id
                for v in (getattr(unit, "image_variants", None) or [])
            ):
                return unit, "asset_unit"
            if any(v.id == variant_id for v in (getattr(unit, "variants", None) or [])):
                return unit, "image_asset"
        return None, None

    def select_series_asset_variant(
        self, series_id: str, asset_id: str, asset_type: str, variant_id: str
    ) -> Series:
        """Select one generated variant as the asset's active image."""
        with self._save_lock:
            series, target_asset = self._find_series_asset(
                series_id, asset_id, asset_type
            )
            unit, kind = self._find_series_image_unit(
                target_asset, asset_type, variant_id
            )
            if unit is None:
                raise ValueError("Variant not found for this asset")
            if kind == "asset_unit":
                unit.selected_image_id = variant_id
                chosen = next(v for v in unit.image_variants if v.id == variant_id)
            else:
                unit.selected_id = variant_id
                chosen = next(v for v in unit.variants if v.id == variant_id)

            if asset_type == "character":
                if unit is target_asset.reference_sheet:
                    target_asset.image_url = chosen.url
                    target_asset.avatar_url = chosen.url
                elif unit is target_asset.full_body_asset:
                    target_asset.full_body_image_url = chosen.url
                elif unit is target_asset.three_view_asset:
                    target_asset.three_view_image_url = chosen.url
                elif unit is target_asset.headshot_asset:
                    target_asset.headshot_image_url = chosen.url
            else:
                target_asset.image_url = chosen.url
            series.updated_at = time.time()
            self._save_series_data_unlocked()
            return series

    def delete_series_asset(
        self, series_id: str, asset_id: str, asset_type: str
    ) -> Series:
        """Delete a single asset from a Series library."""
        with self._save_lock:
            series, _ = self._find_series_asset(series_id, asset_id, asset_type)
            pool_attr = {"character": "characters", "scene": "scenes", "prop": "props"}[
                asset_type
            ]
            pool = [x for x in getattr(series, pool_attr) if x.id != asset_id]
            setattr(series, pool_attr, pool)
            series.updated_at = time.time()
            self._save_series_data_unlocked()
            return series

    def merge_series_assets(
        self, series_id: str, source_id: str, target_id: str, asset_type: str
    ) -> Series:
        """Merge a series asset into another (media + metadata), then remove source."""
        if source_id == target_id:
            raise ValueError("Cannot merge an asset into itself")
        with self._save_lock:
            from .models import AssetUnit, ImageAsset

            series, source = self._find_series_asset(series_id, source_id, asset_type)
            _, target = self._find_series_asset(series_id, target_id, asset_type)
            pool_attr = {"character": "characters", "scene": "scenes", "prop": "props"}[
                asset_type
            ]
            if asset_type == "character":
                src = source.reference_sheet or AssetUnit()
                tgt = target.reference_sheet or AssetUnit()
                urls = {v.url for v in tgt.image_variants}
                for v in src.image_variants:
                    if v.url not in urls:
                        tgt.image_variants.append(v)
                        urls.add(v.url)
                if not tgt.selected_image_id and tgt.image_variants:
                    tgt.selected_image_id = tgt.image_variants[0].id
                target.reference_sheet = tgt
                rank = {"主角": 4, "重要配角": 3, "配角": 2, "龙套": 1}
                if rank.get(str(source.role or ""), 0) > rank.get(
                    str(target.role or ""), 0
                ):
                    target.role = source.role
                for attr in (
                    "stage",
                    "persona",
                    "disposition",
                    "age",
                    "gender",
                    "clothing",
                    "voice_id",
                    "image_url",
                    "avatar_url",
                    "full_body_image_url",
                    "three_view_image_url",
                    "headshot_image_url",
                    "full_body",
                    "three_views",
                    "head_shot",
                    "full_body_asset",
                    "three_view_asset",
                    "headshot_asset",
                ):
                    if not getattr(target, attr, None) and getattr(source, attr, None):
                        setattr(target, attr, getattr(source, attr))
                if hasattr(target, "visual_weight"):
                    target.visual_weight = max(
                        target.visual_weight or 0, source.visual_weight or 0
                    )
            else:
                src = source.image_asset or ImageAsset()
                tgt = target.image_asset or ImageAsset()
                urls = {v.url for v in tgt.variants}
                for v in src.variants:
                    if v.url not in urls:
                        tgt.variants.append(v)
                        urls.add(v.url)
                if not tgt.selected_id and tgt.variants:
                    tgt.selected_id = tgt.variants[0].id
                target.image_asset = tgt
                if asset_type == "scene":
                    extra_fields = (
                        "location_group",
                        "context",
                        "time_of_day",
                        "lighting_mood",
                    )
                else:
                    extra_fields = (
                        "object_prompt_en",
                        "context",
                        "asset_kind",
                        "object_count",
                        "material",
                        "color",
                        "scale",
                    )
                for attr in extra_fields:
                    if not getattr(target, attr, None) and getattr(source, attr, None):
                        setattr(target, attr, getattr(source, attr))
                target.video_assets = list(target.video_assets or []) + [
                    v
                    for v in (source.video_assets or [])
                    if v.id not in {x.id for x in (target.video_assets or [])}
                ]
                if hasattr(target, "visual_weight"):
                    target.visual_weight = max(
                        target.visual_weight or 0, source.visual_weight or 0
                    )

            target.aliases = list(
                dict.fromkeys((target.aliases or []) + (source.aliases or []))
            )
            for attr in ("description", "prompt_en"):
                if len(str(getattr(source, attr) or "")) > len(
                    str(getattr(target, attr) or "")
                ):
                    setattr(target, attr, getattr(source, attr))
            if not target.locked:
                target.locked = source.locked
            if not target.starred:
                target.starred = source.starred

            setattr(
                series,
                pool_attr,
                [x for x in getattr(series, pool_attr) if x.id != source_id],
            )
            for episode_id in series.episode_ids:
                episode = self.scripts.get(episode_id)
                if not episode:
                    continue
                for frame in episode.frames or []:
                    if frame.scene_id == source_id:
                        frame.scene_id = target_id
                    frame.character_ids = [
                        target_id if x == source_id else x
                        for x in (frame.character_ids or [])
                    ]
                    frame.prop_ids = [
                        target_id if x == source_id else x
                        for x in (frame.prop_ids or [])
                    ]
            series.updated_at = time.time()
            self._save_series_data_unlocked()
            self._save_data()
            return series

    def _series_asset_media_urls(self, asset, asset_type: str) -> set:
        urls = set()
        if asset_type == "character":
            rs = getattr(asset, "reference_sheet", None)
            for v in getattr(rs, "image_variants", None) or []:
                if getattr(v, "url", None):
                    urls.add(v.url)
            for attr in (
                "image_url",
                "avatar_url",
                "full_body_image_url",
                "three_view_image_url",
                "headshot_image_url",
            ):
                u = getattr(asset, attr, None)
                if u:
                    urls.add(u)
        else:
            ia = getattr(asset, "image_asset", None)
            for v in getattr(ia, "variants", None) or []:
                if getattr(v, "url", None):
                    urls.add(v.url)
            u = getattr(asset, "image_url", None)
            if u:
                urls.add(u)
        return urls

    def _clear_series_asset_media(self, asset, asset_type: str) -> None:
        from .models import AssetUnit, ImageAsset

        urls = self._series_asset_media_urls(asset, asset_type)
        if asset_type == "character":
            asset.reference_sheet = AssetUnit()
            self._clear_character_media_fallbacks(asset)
        else:
            asset.image_asset = ImageAsset()
            asset.image_url = None
        for url in urls:
            if not url or url.startswith("uploads/"):
                continue
            path = os.path.join("output", url.lstrip("/"))
            try:
                if os.path.isfile(path):
                    os.remove(path)
            except Exception:
                logger.warning("Failed to remove old asset image %s", path)

    def prepare_regenerate_all_series_assets(
        self, series_id: str, preserve_imported: bool = True
    ) -> tuple:
        """Clear generated media (keep imported uploads) and queue generation
        for every remaining asset in the series."""
        series = self.series_store.get(series_id)
        if not series:
            raise ValueError("Series not found")
        task_ids = []
        skipped = 0
        with self._save_lock:
            for asset_type, pool_attr in (
                ("character", "characters"),
                ("scene", "scenes"),
                ("prop", "props"),
            ):
                for asset in list(getattr(series, pool_attr) or []):
                    urls = self._series_asset_media_urls(asset, asset_type)
                    imported = any(u.startswith("uploads/") for u in urls)
                    if preserve_imported and imported:
                        asset.locked = True
                        skipped += 1
                        continue
                    if getattr(asset, "locked", False):
                        asset.locked = False
                    self._clear_series_asset_media(asset, asset_type)
                    generation_type = (
                        "reference_sheet" if asset_type == "character" else "all"
                    )
                    _, task_id = self.generate_series_asset(
                        series_id,
                        asset.id,
                        asset_type,
                        generation_type=generation_type,
                    )
                    task_ids.append(task_id)
            series.updated_at = time.time()
            self._save_series_data_unlocked()
            self._save_data()
        logger.info(
            "Prepared %d asset regenerations (skipped %d imported)",
            len(task_ids),
            skipped,
        )
        return task_ids, skipped

    def process_task_ids(self, task_ids: list) -> None:
        for task_id in task_ids:
            try:
                self.process_asset_generation_task(task_id)
            except Exception:
                logger.exception("Asset task %s failed", task_id)

    def delete_series_asset_variant(
        self, series_id: str, asset_id: str, asset_type: str, variant_id: str
    ) -> Series:
        """Delete a single variant from any of a Series asset's image units."""
        with self._save_lock:
            series, target = self._find_series_asset(series_id, asset_id, asset_type)
            unit, kind = self._find_series_image_unit(target, asset_type, variant_id)
            if unit is None:
                raise ValueError("Variant not found for this asset")
            if kind == "asset_unit":
                remaining = [v for v in unit.image_variants if v.id != variant_id]
                unit.image_variants = remaining
                if unit.selected_image_id == variant_id:
                    unit.selected_image_id = remaining[0].id if remaining else None
            else:
                remaining = [v for v in unit.variants if v.id != variant_id]
                unit.variants = remaining
                if unit.selected_id == variant_id:
                    unit.selected_id = remaining[0].id if remaining else None
            if (
                asset_type == "character"
                and kind == "asset_unit"
                and unit is target.reference_sheet
                and not unit.image_variants
            ):
                self._clear_character_media_fallbacks(target)
            series.updated_at = time.time()
            self._save_series_data_unlocked()
            return series

    def generate_series_asset_from_reference(
        self,
        series_id: str,
        asset_id: str,
        asset_type: str,
        reference_image_path: str,
        prompt: str,
        negative_prompt: str = "",
        strength: float = 0.62,
        size: str = "768*1024",
        mode: str = "img2img",
        generation_type: str = "reference_sheet",
    ) -> Series:
        """Generate a styled variant from a user-supplied reference photo."""
        from .models import GenerationStatus, ImageAsset, ImageVariant

        with self._save_lock:
            series, target = self._find_series_asset(series_id, asset_id, asset_type)
            if getattr(target, "locked", False):
                raise ValueError(
                    f"{asset_type.capitalize()} {asset_id} is locked; unlock it before generating"
                )
            variant_id = str(uuid.uuid4())
            subdir = {"character": "characters", "scene": "scenes", "prop": "props"}[
                asset_type
            ]
            out_path = os.path.join(
                "output", "assets", subdir, f"{asset_id}_refgen_{variant_id}.png"
            )
            os.makedirs(os.path.dirname(out_path), exist_ok=True)

            model = self.asset_generator._get_model_for(None)
            model.generate(
                prompt,
                out_path,
                ref_image_paths=[reference_image_path],
                mode=mode,
                strength=strength,
                negative_prompt=negative_prompt,
                size=size,
            )

            rel_path = os.path.relpath(out_path, "output")
            variant = ImageVariant(id=variant_id, url=rel_path, prompt_used=prompt)
            if asset_type != "character":
                unit = target.image_asset
                unit.variants.append(variant)
                unit.selected_id = variant_id
                target.image_url = rel_path
            elif generation_type == "full_body":
                if not target.full_body_asset:
                    target.full_body_asset = ImageAsset()
                target.full_body_asset.variants.append(variant)
                target.full_body_asset.selected_id = variant_id
                target.full_body_image_url = rel_path
                target.image_url = rel_path
            elif generation_type == "three_view":
                if not target.three_view_asset:
                    target.three_view_asset = ImageAsset()
                target.three_view_asset.variants.append(variant)
                target.three_view_asset.selected_id = variant_id
                target.three_view_image_url = rel_path
            elif generation_type == "headshot":
                if not target.headshot_asset:
                    target.headshot_asset = ImageAsset()
                target.headshot_asset.variants.append(variant)
                target.headshot_asset.selected_id = variant_id
                target.headshot_image_url = rel_path
            else:
                unit = target.reference_sheet
                unit.image_variants.append(variant)
                unit.selected_image_id = variant_id
                target.image_url = rel_path
                target.avatar_url = rel_path
            try:
                target.status = GenerationStatus.COMPLETED
            except Exception:
                pass
            series.updated_at = time.time()
            self._save_series_data_unlocked()
            return series

    def update_series_asset_image(
        self, series_id: str, asset_id: str, asset_type: str, image_url: str
    ) -> Series:
        """Updates the image URL of a Series asset."""
        with self._save_lock:
            series, target_asset = self._find_series_asset(
                series_id, asset_id, asset_type
            )
            target_asset.image_url = image_url
            if asset_type == "character":
                target_asset.avatar_url = image_url
            self._save_series_data_unlocked()
            return series

    def update_series_asset_attributes(
        self, series_id: str, asset_id: str, asset_type: str, attributes: Dict[str, Any]
    ) -> Series:
        """Updates arbitrary attributes of a Series asset."""
        with self._save_lock:
            series, target_asset = self._find_series_asset(
                series_id, asset_id, asset_type
            )
            for key, value in attributes.items():
                if hasattr(target_asset, key) and key not in ("id", "status", "locked"):
                    setattr(target_asset, key, value)
            series.updated_at = time.time()
            self._save_series_data_unlocked()
            return series

    def generate_series_asset(
        self,
        series_id: str,
        asset_id: str,
        asset_type: str,
        style_preset: str = None,
        reference_image_url: str = None,
        style_prompt: str = None,
        generation_type: str = "all",
        prompt: str = None,
        apply_style: bool = True,
        negative_prompt: str = None,
        batch_size: int = 1,
        model_name: str = None,
    ) -> tuple:
        """Generate a Series asset. Creates an async task like project asset generation.
        Returns (series, task_id)."""
        series = self.series_store.get(series_id)
        if not series:
            raise ValueError("Series not found")

        asset_pool = (
            series.characters
            if asset_type == "character"
            else series.scenes
            if asset_type == "scene"
            else series.props
        )
        locked_target = next((a for a in asset_pool if a.id == asset_id), None)
        if locked_target is not None and getattr(locked_target, "locked", False):
            raise ValueError(
                f"{asset_type.capitalize()} {asset_id} is locked; unlock it before generating"
            )

        t2i_model = model_name or series.model_settings.t2i_model

        from .assets import ASPECT_RATIO_TO_SIZE

        if asset_type == "character":
            aspect_ratio = series.model_settings.character_aspect_ratio
            default_size = "576*1024"
        elif asset_type == "scene":
            aspect_ratio = series.model_settings.scene_aspect_ratio
            default_size = "1024*576"
        elif asset_type == "prop":
            aspect_ratio = series.model_settings.prop_aspect_ratio
            default_size = "1024*1024"
        else:
            aspect_ratio = "9:16"
            default_size = "576*1024"
        effective_size = ASPECT_RATIO_TO_SIZE.get(aspect_ratio, default_size)

        effective_positive_prompt = ""
        effective_negative_prompt = negative_prompt or ""
        resolved_art_dir = series.art_direction
        if isinstance(resolved_art_dir, dict):
            resolved_art_dir = ArtDirection(**resolved_art_dir)
        if apply_style:
            if resolved_art_dir and resolved_art_dir.style_config:
                effective_positive_prompt = resolved_art_dir.style_config.get(
                    "positive_prompt", ""
                )
                global_neg = resolved_art_dir.style_config.get("negative_prompt", "")
                if global_neg:
                    effective_negative_prompt = (
                        f"{effective_negative_prompt}, {global_neg}"
                        if effective_negative_prompt
                        else global_neg
                    )
            elif style_prompt:
                effective_positive_prompt = style_prompt
            elif style_preset:
                effective_positive_prompt = f"{style_preset} style"

        task_id = str(uuid.uuid4())
        self.asset_generation_tasks[task_id] = {
            "status": "pending",
            "progress": 0,
            "error": None,
            "script_id": series_id,  # reuse field name for task lookup
            "asset_id": asset_id,
            "asset_type": asset_type,
            "created_at": time.time(),
            "is_series": True,
            "params": {
                "style_preset": style_preset,
                "reference_image_url": reference_image_url,
                "effective_positive_prompt": effective_positive_prompt,
                "effective_negative_prompt": effective_negative_prompt,
                "generation_type": generation_type,
                "prompt": prompt,
                "apply_style": apply_style,
                "batch_size": batch_size,
                "t2i_model": t2i_model,
                "effective_size": effective_size,
            },
        }
        return series, task_id

    def import_assets_from_series(
        self, target_series_id: str, source_series_id: str, asset_ids: List[str]
    ) -> Tuple[Series, List[str], List[str]]:
        """Deep-copy selected assets from source Series to target Series.
        Returns (target_series, imported_ids, skipped_ids)."""
        with self._save_lock:
            target = self.series_store.get(target_series_id)
            if not target:
                raise ValueError("Target series not found")
            source = self.series_store.get(source_series_id)
            if not source:
                raise ValueError("Source series not found")

            # Build lookup of all source assets
            source_assets = {}
            for c in source.characters:
                source_assets[c.id] = ("character", c)
            for s in source.scenes:
                source_assets[s.id] = ("scene", s)
            for p in source.props:
                source_assets[p.id] = ("prop", p)

            imported_ids = []
            skipped_ids = []
            for aid in asset_ids:
                if aid not in source_assets:
                    skipped_ids.append(aid)
                    continue
                asset_type, asset = source_assets[aid]
                # Deep copy with new ID
                import copy

                new_asset = copy.deepcopy(asset)
                new_asset.id = str(uuid.uuid4())
                if asset_type == "character":
                    target.characters.append(new_asset)
                elif asset_type == "scene":
                    target.scenes.append(new_asset)
                elif asset_type == "prop":
                    target.props.append(new_asset)
                imported_ids.append(aid)

            target.updated_at = time.time()
            self._save_series_data_unlocked()
            return target, imported_ids, skipped_ids

    def get_effective_prompt(
        self, prompt_type: str, episode: Script, series: Optional[Series] = None
    ) -> str:
        """Three-level fallback: Episode -> Series -> system default."""
        valid_prompt_types = (
            "storyboard_polish",
            "video_polish",
            "r2v_polish",
            "storyboard_extraction",
        )
        if prompt_type not in valid_prompt_types:
            raise ValueError(
                f"Invalid prompt_type: {prompt_type}. Must be one of {valid_prompt_types}"
            )
        from .llm import (
            DEFAULT_STORYBOARD_POLISH_PROMPT,
            DEFAULT_VIDEO_POLISH_PROMPT,
            DEFAULT_R2V_POLISH_PROMPT,
            DEFAULT_STORYBOARD_EXTRACTION_PROMPT,
        )

        defaults = {
            "storyboard_polish": DEFAULT_STORYBOARD_POLISH_PROMPT,
            "video_polish": DEFAULT_VIDEO_POLISH_PROMPT,
            "r2v_polish": DEFAULT_R2V_POLISH_PROMPT,
            "storyboard_extraction": DEFAULT_STORYBOARD_EXTRACTION_PROMPT,
        }
        episode_value = getattr(episode.prompt_config, prompt_type, "")
        if episode_value.strip():
            return episode_value
        if series:
            series_value = getattr(series.prompt_config, prompt_type, "")
            if series_value.strip():
                return series_value
        return defaults.get(prompt_type, "")
