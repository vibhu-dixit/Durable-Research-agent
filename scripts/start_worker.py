import os
import sys

# Ensure project root is in system path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.temporal.worker import run_worker
import asyncio

if __name__ == "__main__":
    try:
        asyncio.run(run_worker())
    except KeyboardInterrupt:
        print("\nWorker stopped.")
