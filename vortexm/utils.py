from typing import Any

def save(pipeline: Any, path: str) -> None:
    import joblib
    joblib.dump(pipeline, path)

def load(path: str) -> Any:
    import joblib
    pipeline = joblib.load(path)
    return pipeline