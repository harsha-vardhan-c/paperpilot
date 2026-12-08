"""Exercise the real Streamlit entry point and session constructor without a key."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from streamlit.testing.v1 import AppTest

def start():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"streamlit_app.py"), default_timeout=60).run()
    assert not app.exception, [e.message for e in app.exception]
    assert any(t.value == "Your research library" for t in app.title), [t.value for t in app.title]
    return app

first = start()
second = start()
a = first.session_state["paperpilot_engine"]
b = second.session_state["paperpilot_engine"]
assert a.data_dir != b.data_dir
assert a.store.col.name != b.store.col.name
first.run()
assert not first.exception, [e.message for e in first.exception]
assert first.session_state["paperpilot_engine"].data_dir == a.data_dir
print("Streamlit startup, rerun and two isolated session constructors passed.")
