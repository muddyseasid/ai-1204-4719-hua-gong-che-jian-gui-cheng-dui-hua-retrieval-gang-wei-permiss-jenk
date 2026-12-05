.PHONY: test demo degraded serve clean

test:
	PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=src python3 -m sop_rag_sentinel.cli demo

degraded:
	PYTHONPATH=src python3 -m sop_rag_sentinel.cli degraded

serve:
	PYTHONPATH=src python3 -m sop_rag_sentinel.server --host 127.0.0.1 --port 8000

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf data/*.sqlite3 data/*.sqlite3-wal data/*.sqlite3-shm
