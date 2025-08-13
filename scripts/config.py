"""
Configuration file containing all constant variables used across the project.
"""
from pathlib import Path
import os
import dotenv

dotenv.load_dotenv()

API_URL = os.getenv("API_URL")

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_PATH = PROJECT_ROOT / 'data'
MODELS_PATH = PROJECT_ROOT / 'models'

MATRICES_LINKS_PATH = DATA_PATH / 'matrices_links.xlsx'
DATA_API_PATH = DATA_PATH / 'data_api.json'
DATA_MATRICES_PATH = DATA_PATH / 'data_matrices.csv'

LOGS_PATH = MODELS_PATH / 'logs'