"""
Builds *_ml.ipynb copies of the two DLI notebooks with our evaluation cells. Run inside the container:
    docker exec dli python3 /nvdli-nano/data/ml/make_ml_notebooks.py
The originals are not modified. Changes in the copies:
  * camera cell of regression = camera cell of the (already adapted) classification notebook
  * Train always uses dataset A (B is the held-out test set); 'evaluate' uses the selected one
  * default epochs 10; regression no longer saves an untrained model over my_xy_model.pth on start
  * evaluation cells inserted before the final "release camera" cell
"""
import copy
import io
import json
import os

ROOT = '/nvdli-nano'
BACKUP = '/nvdli-nano/data/ml/notebooks'


def load(path):
    with io.open(path, encoding='utf-8') as f:
        return json.load(f)


def src(cell):
    return ''.join(cell['source'])


def set_src(cell, text):
    cell['source'] = text.splitlines(True)


def code(text):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': text.splitlines(True)}


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.splitlines(True)}


def find(nb, needle):
    hits = [c for c in nb['cells'] if c['cell_type'] == 'code' and needle in src(c)]
    assert len(hits) == 1, 'expected one cell containing %r, found %d' % (needle, len(hits))
    return hits[0]


def replace(cell, old, new):
    s = src(cell)
    assert s.count(old) == 1, 'patch target not found: %r' % old
    set_src(cell, s.replace(old, new))


def patch_training(nb):
    c = find(nb, 'def train_eval(is_training)')
    replace(c, "        train_loader = torch.utils.data.DataLoader(\n            dataset,",
            "        # ML: Train always uses dataset A (B = held-out test set); 'evaluate' uses the selected one\n"
            "        train_set = datasets[DATASETS[0]] if is_training else dataset\n"
            "        print('%s on %d images' % ('train' if is_training else 'evaluate', len(train_set)))\n"
            "        train_loader = torch.utils.data.DataLoader(\n            train_set,")
    replace(c, 'progress_widget.value = i / len(dataset)', 'progress_widget.value = i / len(train_set)')
    replace(c, "ipywidgets.IntText(description='epochs', value=1)", "ipywidgets.IntText(description='epochs', value=10)")


SETUP = """# ML setup: helpers live in /nvdli-nano/data/ml (= ~/nvdli-data/ml on the Jetson host)
import sys, os, importlib
sys.path.insert(0, '/nvdli-nano/data/ml')
import edge_eval as ee; importlib.reload(ee)
RESULTS = '/nvdli-nano/data/results/' + TASK
os.makedirs(RESULTS, exist_ok=True)
for name in DATASETS:
    print('dataset %s:' % name, {c: datasets[name].get_count(c) for c in CATEGORIES})
print('power state:', dict(ee.power_state()))
"""

SNAPSHOT = """# Save the current model for the report. Run after every training round.
MODEL_TAG = 'initial'   # 'initial' after the first training, 'improved' after retraining with more data
torch.save(model.state_dict(), '%s/model_%s.pth' % (RESULTS, MODEL_TAG))
print('saved %s/model_%s.pth' % (RESULTS, MODEL_TAG))
"""

CLS_CELLS = [
    md("# ML part: evaluation\n"
       "Workflow: collect **A** (training, 30/class) and **B** (test, ~10/class, different conditions) above → "
       "**Train** (always on A, 10 epochs) → run the cells below with `MODEL_TAG = 'initial'` → add 20–30 images/class "
       "to A → Train 5 epochs → same cells with `MODEL_TAG = 'improved'`. Results: `/nvdli-nano/data/results/`."),
    code(SETUP),
    code(SNAPSHOT),
    md("## Generalisation protocol (README step 6/7)\n"
       "For each condition: 10 trials per class. Pick the condition, show the gesture, click the button with the "
       "**true** class. The table counts accuracy per model tag and condition (`trials.csv`; frames in `trial_frames/`)."),
    code("logger = ee.TrialLogger(model, camera, preprocess, CATEGORIES, RESULTS + '/trials.csv', model_tag=MODEL_TAG)\n"
         "display(logger.widget)\n"),
    md("## Offline accuracy on the held-out dataset B"),
    code("acc, cm = ee.classification_eval(model, '/nvdli-nano/data/classification/%s_B' % TASK, CATEGORIES)\n"),
    md("## Edge-AI: MAXN vs 5 W\n"
       "On the Jetson host: `sudo nvpmodel -m 0` (MAXN) or `sudo nvpmodel -m 1` (5 W). Run this cell, then during the "
       "~60 s of live inference: `sudo tegrastats --interval 1000 --logfile ~/nvdli-data/results/MAXN.log` "
       "(Ctrl+C to stop), and `python3 ~/nvdli-data/ml/tegrastats_summary.py ~/nvdli-data/results/*.log`."),
    code("POWER_MODE = 'MAXN'   # 'MAXN' or '5W'\n"
         "state_widget.value = 'stop'; time.sleep(1)   # the live thread would compete for the GPU\n"
         "ee.measure_latency(model, preprocess, camera.value, POWER_MODE, csv_path=RESULTS + '/latency.csv')\n"
         "state_widget.value = 'live'   # back to live inference for the tegrastats minute\n"),
]

REG_CELLS = [
    md("# ML part: evaluation\n"
       "Workflow: collect **A** (training, 20/landmark) and **B** (test, ≥10 unseen poses/landmark: select dataset B "
       "and click the landmark as usual) → **Train** (always on A, 10 epochs) → cells below with "
       "`MODEL_TAG = 'initial'` → add data to A → Train 5 epochs → same cells with `MODEL_TAG = 'improved'`."),
    code(SETUP),
    code(SNAPSHOT),
    md("## Mean localisation error on dataset B (README step 4)\n"
       "Error in pixels and normalised by the image diagonal. Overlays (green = target, red = prediction) in "
       "`results/face/overlays/<tag>/`."),
    code("summary = ee.regression_eval(model, '/nvdli-nano/data/regression/%s_B' % TASK, CATEGORIES,\n"
         "                             csv_path='%s/errors_%s.csv' % (RESULTS, MODEL_TAG),\n"
         "                             overlay_dir=RESULTS + '/overlays', tag=MODEL_TAG)\n"),
]


def insert_before_release(nb, cells):
    idx = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' and 'os._exit' in src(c)]
    assert len(idx) == 1
    i = idx[0]
    while i > 0 and nb['cells'][i - 1]['cell_type'] == 'markdown':  # keep the cell's heading with it
        i -= 1
    nb['cells'][i:i] = copy.deepcopy(cells)


def clear_outputs(nb):
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            c['outputs'] = []
            c['execution_count'] = None


def save(nb, path):
    for p in (path, os.path.join(BACKUP, os.path.basename(path))):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with io.open(p, 'w', encoding='utf-8') as f:
            f.write(json.dumps(nb, indent=1, ensure_ascii=False))
        print('written', p)


cls = load(ROOT + '/classification/classification_interactive.ipynb')
camera_src = src(find(cls, 'camera.running = True'))
patch_training(cls)
insert_before_release(cls, CLS_CELLS)
clear_outputs(cls)
save(cls, ROOT + '/classification/classification_interactive_ml.ipynb')

reg = load(ROOT + '/regression/regression_interactive.ipynb')
set_src(find(reg, 'camera.running = True'), camera_src)
patch_training(reg)
replace(find(reg, 'model_save_button.click()'), 'model_save_button.click()\n',
        "# model_save_button.click()  # ML: disabled, it overwrote a trained model with an untrained one\n")
insert_before_release(reg, REG_CELLS)
clear_outputs(reg)
save(reg, ROOT + '/regression/regression_interactive_ml.ipynb')
