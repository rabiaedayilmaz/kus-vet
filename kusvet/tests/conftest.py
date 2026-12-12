import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# Testler gerçek servislere gitmez.
os.environ.update({"GEMINI_API_KEY": "test", "PINECONE_API_KEY": "test",
                   "OPENROUTER_API_KEY": "test", "PINECONE_HOST": "example.invalid",
                   "CACHE_TTL": "0", "QUERY_REWRITE": "false", "RATE_LIMIT_PER_MIN": "3", "PROXY_HOPS": "1"})
