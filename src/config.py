from pathlib import Path
import os

# Check for Google Colab environment
try:
    import google.colab # type: ignore
    in_colab = True
except ImportError:
    in_colab = False

# ============ CONFIGURATION ============

class Config:
    """
    Configuration class for project paths and model parameters.
    """

    def __init__(self, PROJ_ROOT: Path = None, RESULTS_DIR: Path = None):
        """
        Initialize the configuration class with optional project root directory.
        If no project root is provided, it will be inferred based on the environment (Colab or local).
        
        Args:
        - PROJ_ROOT (Path, optional): Path to the project root. If None, it's inferred.
        """

        self._results_dir = RESULTS_DIR

        if PROJ_ROOT is None:
            if in_colab:
                if Path.cwd() != Path('/content/ASD_NT_GW_em_gz'):
                    os.chdir('/content/ASD_NT_GW_em_gz')
                self.PROJ_ROOT: Path = Path.cwd()
            else:
                self.PROJ_ROOT: Path = Path.cwd().parent
        else:
            self.PROJ_ROOT: Path = PROJ_ROOT

        self._init_paths()
        self._create_dirs()

    def _init_paths(self):
        """Initialize all path attributes based on the PROJ_ROOT."""
        # ================= DATA =================
        self.DATA_DIR: Path = self.PROJ_ROOT / "data"
        self.FRAMES_DIR: Path = self.DATA_DIR / "frames"
        if in_colab:
            self.INTERIM_DATA_DIR: Path = Path("/content/drive/MyDrive/interim")
            self.RAW_GW_DATA_DIR: Path = Path("/content/drive/MyDrive/ASD_NT_GW_em_gz/GW_data")
        else:
            self.INTERIM_DATA_DIR: Path = self.DATA_DIR / "interim"
            self.RAW_GW_DATA_DIR: Path = self.DATA_DIR / "GW_data"
            
        self.LABELS_DATA_PATH: Path = self.DATA_DIR / "crowdsource annotations" / "30s_Clips_NT_ASD_Labels.csv"
        self.EMOTIONAL_HUMAN_ANNOTATION_DIR: Path = self.DATA_DIR / "crowdsource annotations" / "emotional_human_annotation"
        self.GAZE_HUMAN_ANNOTATION_DIR: Path = self.DATA_DIR / "crowdsource annotations" / "gaze_human_annotation"
        
        # ================= FEATURES =================
        self.FEATURES_DIR: Path = self.PROJ_ROOT / "features"
        
        # Experiments 1: AI Features
        self.AI_FEATURES_DIR: Path = self.FEATURES_DIR / "AI"
        self.AI_FACIAL_FEATURES_DIR: Path = self.AI_FEATURES_DIR / "facial"
        self.AI_GAZE_FEATURES_DIR: Path = self.AI_FEATURES_DIR / "gaze"
        
        # Experiments 2: Humanized AI Features
        self.AI_HUMANIZED_FEATURES_DIR: Path = self.FEATURES_DIR / "AI_Humanized"
        self.HUMANIZED_FACIAL_FEATURES_DIR: Path = self.AI_HUMANIZED_FEATURES_DIR / "facial"
        self.HUMANIZED_GAZE_FEATURES_DIR: Path = self.AI_HUMANIZED_FEATURES_DIR / "gaze"
        
        # Experiments 3: Pure Emotional Human Annotation Features (No AI)
        self.PURE_HUMAN_ANNOTATION_FACIAL_FEATURES_DIR: Path = self.FEATURES_DIR / "pure_human" / "facial"
        self.PURE_HUMAN_ANNOTATION_GAZE_FEATURES_DIR: Path = self.FEATURES_DIR / "pure_human" / "gaze"        
        
        # Experiments 4: Combined Features
        self.COMBINED_FEATURES_DIR: Path = self.FEATURES_DIR / "combined_features"
        
        self.COMBINED_FACIAL_GAZE_AI_DIR: Path = self.COMBINED_FEATURES_DIR / "facial_gaze_ai"
        self.COMBINED_FACIAL_GAZE_HUMANIZED_DIR: Path = self.COMBINED_FEATURES_DIR / "facial_gaze_humanized"
        self.COMBINED_FACIAL_GAZE_PURE_HUMAN_DIR: Path = self.COMBINED_FEATURES_DIR / "facial_gaze_pure_human"
        
        # ================= RESULTS =================
        if self._results_dir is None:
            self.RESULTS_DIR: Path = self.PROJ_ROOT / "results"
        else:
            results_dir = Path(self._results_dir).expanduser()
            self.RESULTS_DIR: Path = (
                results_dir if results_dir.is_absolute() else self.PROJ_ROOT / results_dir
            )

    def _create_dirs(self):
        """Helper function to create required dirs"""
        dirs = [
            self.FRAMES_DIR,
            self.INTERIM_DATA_DIR,
            self.AI_FEATURES_DIR,
            self.AI_FACIAL_FEATURES_DIR,
            self.AI_GAZE_FEATURES_DIR,
            self.HUMANIZED_FACIAL_FEATURES_DIR,
            self.HUMANIZED_GAZE_FEATURES_DIR,
            self.PURE_HUMAN_ANNOTATION_FACIAL_FEATURES_DIR,
            self.COMBINED_FACIAL_GAZE_AI_DIR,
            self.COMBINED_FACIAL_GAZE_HUMANIZED_DIR,
            self.COMBINED_FACIAL_GAZE_PURE_HUMAN_DIR,
            self.RESULTS_DIR,
        ]
        for directory in dirs:
            directory.mkdir(parents=True, exist_ok=True)
        
        # Gaze is having binary features with no thresholds value, thus the pure is corsponded to the HUMANIZED_GAZE_FEATURES_DIR
        link = self.PURE_HUMAN_ANNOTATION_GAZE_FEATURES_DIR
        target = os.path.relpath(self.HUMANIZED_GAZE_FEATURES_DIR, link.parent)
        if link.is_symlink():
            if os.readlink(link) == target:
                return
            os.remove(link)
        elif link.exists():
            os.remove(link)

        os.symlink(target, link)

if __name__ == "__main__":

    config = Config(PROJ_ROOT=None)
