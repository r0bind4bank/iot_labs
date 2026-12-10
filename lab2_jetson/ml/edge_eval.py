"""
Evaluation helpers for the Jetson Nano DLI lab (thumbs classification + FaceXY regression).

The DLI notebooks (classification_interactive.ipynb / regression_interactive.ipynb) already do
data collection, training and live inference. This module adds what the report needs and the
notebooks do not provide:

  * TrialLogger          - the 20-trial x 4-condition generalisation protocol, logged to CSV
  * measure_latency      - latency / FPS for MAXN vs 5 W
  * classification_eval  - offline accuracy + confusion matrix on a held-out dataset folder
  * regression_eval      - mean Euclidean localisation error (px and normalised) on held-out images

Python 3.6 compatible (container nvcr.io/nvidia/dli/dli-nano-ai:v2.0.2-r32.7.1).
Copy this file to ~/nvdli-data on the Jetson -> it is /nvdli-nano/data inside the container:

    import sys; sys.path.insert(0, '/nvdli-nano/data')
    import edge_eval as ee
"""
import csv
import glob
import os
import time
from collections import OrderedDict, defaultdict

import numpy as np
import PIL.Image
import torch
import torch.nn.functional as F
import torchvision.transforms as T

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
# Deterministic version of the notebook's TRANSFORMS (no ColorJitter) for offline evaluation.
EVAL_TRANSFORM = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])

CONDITIONS = ['baseline', 'background', 'distance_position', 'illumination_user']


def _device(model):
    return next(model.parameters()).device


def _load(path, device):
    # Same as the DLI dataset.py: cv2 (BGR) array handed to PIL as if it were RGB. The live
    # preprocess() does the same with camera.value, so the model is trained and run on this order.
    import cv2
    img = PIL.Image.fromarray(cv2.imread(path, cv2.IMREAD_COLOR))
    return EVAL_TRANSFORM(img)[None].to(device), img.size  # size = (W, H)


def _append_csv(path, header, rows):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerows(rows)


# --------------------------------------------------------------------------------------------
# 1. Generalisation protocol (classification): 10 trials per class x 4 conditions
# --------------------------------------------------------------------------------------------
class TrialLogger(object):
    """One button per true class. Show the gesture, click the button with the TRUE class:
    the current camera frame is classified and the trial (truth, prediction, confidence) is
    logged. Accuracy per (model_tag, condition) is shown live and saved to CSV.

        logger = ee.TrialLogger(model, camera, preprocess, dataset.categories,
                                '/nvdli-nano/data/results/thumbs_trials.csv')
        display(logger.widget)
    """

    HEADER = ['time', 'model_tag', 'condition', 'truth', 'pred', 'confidence', 'correct']

    def __init__(self, model, camera, preprocess, categories, csv_path,
                 conditions=CONDITIONS, model_tag='initial', save_frames=True):
        import ipywidgets as w
        self.model, self.camera, self.preprocess = model, camera, preprocess
        self.categories = list(categories)
        self.csv_path = csv_path
        self.frames_dir = os.path.join(os.path.dirname(csv_path), 'trial_frames') if save_frames else None
        os.makedirs(os.path.dirname(csv_path) or '.', exist_ok=True)

        self.rows = []
        self._frames = []  # frame files saved in this session, so undo can delete them
        if os.path.exists(csv_path):
            with open(csv_path) as f:
                self.rows = [r for r in csv.DictReader(f)]

        self.tag_w = w.Text(value=model_tag, description='model tag')
        self.cond_w = w.Dropdown(options=list(conditions), description='condition')
        buttons = []
        for c in self.categories:
            b = w.Button(description='truth: %s' % c, button_style='info')
            b.on_click(lambda _, c=c: self.trial(c))
            buttons.append(b)
        undo = w.Button(description='undo last', button_style='warning')
        undo.on_click(lambda _: self.undo())
        self.status_w = w.HTML()
        self.table_w = w.HTML()
        self.widget = w.VBox([w.HBox([self.tag_w, self.cond_w]), w.HBox(buttons + [undo]),
                              self.status_w, self.table_w])
        self._refresh()

    def predict(self, frame):
        self.model.eval()
        with torch.no_grad():
            out = F.softmax(self.model(self.preprocess(frame)), dim=1).cpu().numpy().flatten()
        i = int(out.argmax())
        return self.categories[i], float(out[i])

    def trial(self, truth):
        frame = self.camera.value
        pred, conf = self.predict(frame)
        row = OrderedDict([('time', time.strftime('%H:%M:%S')), ('model_tag', self.tag_w.value),
                           ('condition', self.cond_w.value), ('truth', truth), ('pred', pred),
                           ('confidence', '%.3f' % conf), ('correct', int(pred == truth))])
        self.rows.append(row)
        self._save()
        if self.frames_dir is not None:
            import cv2
            d = os.path.join(self.frames_dir, row['model_tag'], row['condition'])
            os.makedirs(d, exist_ok=True)
            fp = os.path.join(d, '%03d_truth-%s_pred-%s.jpg' % (len(self.rows), truth, pred))
            cv2.imwrite(fp, frame)
            self._frames.append(fp)
        mark = 'OK' if row['correct'] else 'WRONG'
        self.status_w.value = '<b>%s</b>: truth=%s, pred=%s (%.2f)' % (mark, truth, pred, conf)
        self._refresh()

    def undo(self):
        if self.rows:
            r = self.rows.pop()
            self._save()
            if self._frames and os.path.exists(self._frames[-1]):
                os.remove(self._frames.pop())
            self.status_w.value = 'removed: %s / %s / truth=%s' % (r['model_tag'], r['condition'], r['truth'])
            self._refresh()

    def _save(self):
        with open(self.csv_path, 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=self.HEADER)
            wr.writeheader()
            wr.writerows(self.rows)

    def summary(self):
        """{(model_tag, condition): (n_correct, n_total, per-class counts)}"""
        s = OrderedDict()
        for r in self.rows:
            k = (r['model_tag'], r['condition'])
            c, n, per = s.get(k, (0, 0, defaultdict(int)))
            per[r['truth']] += 1
            s[k] = (c + int(r['correct']), n + 1, per)
        return s

    def _refresh(self):
        lines = ['<table><tr><th>model</th><th>condition</th><th>correct/total</th>'
                 '<th>accuracy</th><th>trials per class</th></tr>']
        for (tag, cond), (c, n, per) in self.summary().items():
            counts = ', '.join('%s:%d' % (k, per[k]) for k in self.categories)
            lines.append('<tr><td>%s</td><td>%s</td><td>%d/%d</td><td>%.0f%%</td><td>%s</td></tr>'
                         % (tag, cond, c, n, 100.0 * c / n, counts))
        lines.append('</table>')
        self.table_w.value = ''.join(lines)


# --------------------------------------------------------------------------------------------
# 2. Edge-AI experiment: latency / FPS (run once in MAXN, once in 5 W)
# --------------------------------------------------------------------------------------------
def power_state():
    """Read from sysfs (visible inside the container). Nano: MAXN -> CPUs 0-3, GPU max 921.6 MHz;
    5 W -> CPUs 0-1, GPU max 640 MHz."""
    def read(p):
        try:
            with open(p) as f:
                return f.read().strip()
        except (IOError, OSError):
            return '?'
    gpu = read('/sys/devices/57000000.gpu/devfreq/57000000.gpu/max_freq')
    return OrderedDict([('cpus_online', read('/sys/devices/system/cpu/online')),
                        ('gpu_max_mhz', round(int(gpu) / 1e6, 1) if gpu.isdigit() else gpu)])


def measure_latency(model, preprocess, frame, mode_label, n_warmup=20, n_iter=200,
                    csv_path=None, softmax=True):
    """Times preprocess + forward + copy to CPU on a fixed camera frame.
    Stop the notebook's live-execution toggle first, otherwise it competes for the GPU.

        ee.measure_latency(model, preprocess, camera.value, 'MAXN',
                           csv_path='/nvdli-nano/data/results/latency.csv')
    """
    model.eval()
    sync = torch.cuda.synchronize if _device(model).type == 'cuda' else (lambda: None)
    t_total, t_model = [], []
    with torch.no_grad():
        for i in range(n_warmup + n_iter):
            t0 = time.perf_counter()
            x = preprocess(frame)
            sync()
            t1 = time.perf_counter()
            y = model(x)
            if softmax:
                y = F.softmax(y, dim=1)
            y.cpu()  # implicit sync
            t2 = time.perf_counter()
            if i >= n_warmup:
                t_total.append((t2 - t0) * 1000.0)
                t_model.append((t2 - t1) * 1000.0)
    t_total, t_model = np.array(t_total), np.array(t_model)
    res = OrderedDict([('mode', mode_label)])
    res.update(power_state())
    res.update([
        ('n_iter', n_iter),
        ('total_mean_ms', round(t_total.mean(), 2)), ('total_p50_ms', round(np.percentile(t_total, 50), 2)),
        ('total_p95_ms', round(np.percentile(t_total, 95), 2)), ('model_mean_ms', round(t_model.mean(), 2)),
        ('fps', round(1000.0 / t_total.mean(), 1)),
    ])
    cpus = res['cpus_online']
    if (mode_label.upper().startswith('MAXN') and cpus != '0-3') or (mode_label.upper().startswith('5W') and cpus == '0-3'):
        print('WARNING: label %r does not match the board state (cpus online %s)' % (mode_label, cpus))
    if csv_path:
        os.makedirs(os.path.dirname(csv_path) or '.', exist_ok=True)
        _append_csv(csv_path, list(res.keys()), [list(res.values())])
    for k, v in res.items():
        print('%-14s %s' % (k, v))
    return res


# --------------------------------------------------------------------------------------------
# 3. Offline classification accuracy on a held-out folder (e.g. dataset B of the notebook)
# --------------------------------------------------------------------------------------------
def classification_eval(model, data_dir, categories):
    """data_dir has one sub-folder per category (the layout the notebook writes), e.g.
    /nvdli-nano/data/classification/thumbs_B. Returns (accuracy, confusion matrix rows=truth)."""
    device = _device(model)
    model.eval()
    cm = np.zeros((len(categories), len(categories)), dtype=int)
    with torch.no_grad():
        for ti, cat in enumerate(categories):
            for p in sorted(glob.glob(os.path.join(data_dir, cat, '*.jpg'))):
                x, _ = _load(p, device)
                cm[ti, int(model(x).argmax(1).item())] += 1
    n = cm.sum()
    acc = float(np.trace(cm)) / n if n else float('nan')
    print('images: %d   accuracy: %.3f' % (n, acc))
    print('confusion (rows = truth, cols = pred):', list(categories))
    for c, r in zip(categories, cm):
        print('  %-14s %s' % (c, r))
    return acc, cm


# --------------------------------------------------------------------------------------------
# 4. Regression (FaceXY): Euclidean localisation error on held-out labelled images
# --------------------------------------------------------------------------------------------
def parse_xy(path):
    """The DLI regression notebook saves samples as '<x>_<y>_<uuid>.jpg' (pixel coordinates)."""
    parts = os.path.basename(path).split('_')
    return float(parts[0]), float(parts[1])


def to_pixels(v, size):
    """Model outputs are normalised to [-1, 1] (xy_dataset.py: x = 2 * (x / width - 0.5))."""
    return (v / 2.0 + 0.5) * size


def regression_eval(model, data_dir, categories, csv_path=None, overlay_dir=None, tag=''):
    """data_dir: one sub-folder per landmark, e.g. /nvdli-nano/data/regression/face_B.
    Output k of the model is landmark categories[k // 2], x for even k and y for odd k.
    Prints and returns the mean error per landmark and overall, in pixels and normalised by the
    image diagonal. overlay_dir: save images with target (green) and prediction (red)."""
    device = _device(model)
    model.eval()
    rows = []
    with torch.no_grad():
        for ci, cat in enumerate(categories):
            for p in sorted(glob.glob(os.path.join(data_dir, cat, '*.jpg'))):
                x, (W, H) = _load(p, device)
                out = model(x).cpu().numpy().flatten()
                xp, yp = to_pixels(out[2 * ci], W), to_pixels(out[2 * ci + 1], H)
                xt, yt = parse_xy(p)
                e = float(np.hypot(xp - xt, yp - yt))
                rows.append([tag, cat, os.path.basename(p), xt, yt, round(xp, 1), round(yp, 1),
                             round(e, 2), round(e / np.hypot(W, H), 4)])
                if overlay_dir:
                    import cv2
                    img = cv2.imread(p)
                    cv2.circle(img, (int(xt), int(yt)), 5, (0, 255, 0), 2)
                    cv2.circle(img, (int(xp), int(yp)), 5, (0, 0, 255), 2)
                    d = os.path.join(overlay_dir, tag or 'model', cat)
                    os.makedirs(d, exist_ok=True)
                    cv2.imwrite(os.path.join(d, os.path.basename(p)), img)
    if not rows:
        print('no images found in', data_dir)
        return None
    e_px = np.array([r[7] for r in rows])
    e_n = np.array([r[8] for r in rows])
    print('%-12s %4s %10s %10s %10s' % ('landmark', 'n', 'mean_px', 'std_px', 'mean_norm'))
    summary = OrderedDict()
    for cat in categories:
        m = np.array([r[1] == cat for r in rows])
        if m.any():
            summary[cat] = (int(m.sum()), e_px[m].mean(), e_n[m].mean())
            print('%-12s %4d %10.2f %10.2f %10.4f' % (cat, m.sum(), e_px[m].mean(), e_px[m].std(), e_n[m].mean()))
    summary['ALL'] = (len(rows), e_px.mean(), e_n.mean())
    print('%-12s %4d %10.2f %10.2f %10.4f' % ('ALL', len(rows), e_px.mean(), e_px.std(), e_n.mean()))
    if csv_path:  # overwritten on every run: use one file per model tag
        os.makedirs(os.path.dirname(csv_path) or '.', exist_ok=True)
        if os.path.exists(csv_path):
            os.remove(csv_path)
        _append_csv(csv_path, ['tag', 'landmark', 'file', 'x_t', 'y_t', 'x_p', 'y_p', 'err_px', 'err_norm'], rows)
    return summary
