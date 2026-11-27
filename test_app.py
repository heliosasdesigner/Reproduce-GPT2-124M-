"""One runnable check: the model has GPT-2's 124,439,808 parameters, every tab renders without an exception before and
after loading OpenAI's weights, our logits match Hugging Face's, and a short training run and sampling work.
Run:  python test_app.py   (needs internet the first time, for the weights and tiny Shakespeare)
"""
from streamlit.testing.v1 import AppTest

from gpt2_model import GPT, GPTConfig, n_params

assert n_params(GPT(GPTConfig())) == 124_439_808

at = AppTest.from_file("app.py", default_timeout=900).run()
assert not at.exception, at.exception
assert [t.label for t in at.tabs] == ["1 · Target", "2 · Model", "3 · Sample", "4 · Train", "Study notes · 筆記"]

at.sidebar.button(key="load_btn").click().run()
assert not at.exception, at.exception  # loading OpenAI's weights into our class must not fail
at.button(key="shakes_btn").click().run()
logit_diff = float(next(m.value for m in at.metric if m.label.startswith("largest logit difference")))
assert logit_diff < 1e-3, logit_diff
# a button's result shows only in the run where it was pressed, so check each one right after its click
at.slider(key="steps").set_value(3).run()
at.button(key="train_btn").click().run()
assert not at.exception, at.exception
assert any("same batch (overfit)" in c.value for c in at.caption), "no training result rendered"
at.button(key="gen").click().run()
assert not at.exception, at.exception
assert sum(t.value.startswith("> Hello, I'm a language model,") for t in at.text) == 5, "expected 5 samples"
at.button(key="gen_rand").click().run()
assert not at.exception, at.exception
assert sum(t.value.startswith("> Hello, I'm a language model,") for t in at.text) == 2, "expected 2 random-model samples"
print(f"ok: 5 tabs render, logits match Hugging Face to {logit_diff:.1e}, training and sampling ran")
