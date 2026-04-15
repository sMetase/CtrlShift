from typing import Dict, Tuple
import logging
import os


def get_git_info(require_clean: bool = True) -> Tuple[str, bool]:
    import subprocess
    commit_hash = subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode().strip()

    status = subprocess.check_output(['git', 'status', '--porcelain']).decode().strip()
    is_clean = (status == "")

    if require_clean and not is_clean:
        raise RuntimeError("You have uncommitted changes. Please commit before running.")

    return commit_hash, is_clean


def setup_logger(name: str = None, level=logging.INFO, log_file: str = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        if log_file is not None:
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger