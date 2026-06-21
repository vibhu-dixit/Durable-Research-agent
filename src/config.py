import os
from dotenv import load_dotenv

# Load .env file if it exists
load_dotenv()

class Config:
    NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
    TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
    TEMPORAL_HOST = os.getenv("TEMPORAL_HOST", "localhost:7233")
    TEMPORAL_NAMESPACE = os.getenv("TEMPORAL_NAMESPACE", "default")
    MODEL_NAME = os.getenv("MODEL_NAME", "google/gemma-4-31b-it")
    MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", "5"))
    NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"

    @classmethod
    def is_configured(cls) -> bool:
        return bool(cls.NVIDIA_API_KEY and cls.TAVILY_API_KEY)
