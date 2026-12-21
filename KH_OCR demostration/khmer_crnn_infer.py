import json, math, collections
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from PIL import Image, ImageOps, ImageFilter
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

H, MAX_W = 64, 1280
PREP = {'orig': {'flatten': False, 'pad': 0.0, 'deskew': False, 'keep_aspect': False}, 'v2': {'flatten': True, 'pad': 0.04, 'deskew': False, 'keep_aspect': True}, 'v2d': {'flatten': True, 'pad': 0.04, 'deskew': True, 'keep_aspect': True}}
ZW_CHARS = ['\u200b', '\u200c', '\u200d', '\u2060', '\ufeff']
NEG_INF = -1e30
CAT_OTHER, CAT_CONS, CAT_INDEP, CAT_DEP, CAT_COENG, CAT_DIAC = 0, 1, 2, 3, 4, 5
_CATMAP = {'consonant': 1, 'indep_vowel': 2, 'dep_vowel': 3, 'coeng': 4, 'diacritic': 5}

def khmer_cat(ch):
    """Coarse Unicode category of one character (used for cluster statistics and the optional decoding rules)."""
    o = ord(ch)
    if 0x1780 <= o <= 0x17A2: return 'consonant'
    if 0x17A3 <= o <= 0x17B3: return 'indep_vowel'
    if o == 0x17D2: return 'coeng'                                   # the subscript marker
    if o in (0x17B4, 0x17B5) or 0x17B6 <= o <= 0x17C5: return 'dep_vowel'
    if 0x17C6 <= o <= 0x17D1 or o in (0x17D3, 0x17DD): return 'diacritic'
    if 0x17E0 <= o <= 0x17E9: return 'khmer_digit'
    if 0x17D4 <= o <= 0x17DC: return 'khmer_punct'
    if ch in ZW_CHARS: return 'zero_width'
    if ch.isspace(): return 'space'
    if ch.isascii() and ch.isalnum(): return 'latin_digit'
    return 'other'


def open_gray(src):
    """Open an image (path or PIL image) as 8-bit gray on a white background (handles transparency)."""
    img = src if isinstance(src, Image.Image) else Image.open(src)
    if img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info):
        img = img.convert('RGBA')
        img = Image.alpha_composite(Image.new('RGBA', img.size, (255, 255, 255, 255)), img)
    return img.convert('L')


def flatten_background(img):
    """Remove uneven lighting / shadows: estimate the paper brightness with a large max-filter on a shrunken copy
    (strokes are thinner than the filter so they vanish from the estimate), then divide it out."""
    w, h = img.size
    f = 4 if min(w, h) >= 32 else 1
    sw, sh = max(1, w // f), max(1, h // f)
    k = min(9, (min(sw, sh) // 2) * 2 - 1)
    if k < 3: return img
    small = img.resize((sw, sh), Image.BILINEAR)
    bg = small.filter(ImageFilter.MaxFilter(k)).filter(ImageFilter.GaussianBlur(max(1, k // 2)))
    bg = np.asarray(bg.resize((w, h), Image.BILINEAR), dtype=np.float32)
    out = np.clip(np.asarray(img, dtype=np.float32) / np.maximum(bg, 32.0) * 255.0, 0, 255)
    return Image.fromarray(out.astype(np.uint8))


def estimate_skew(img, max_deg=3.0, step=0.5):
    """Projection-profile skew estimate (degrees). Only for wide crops; returns 0 unless the gain is clear."""
    w, h = img.size
    if w < 3 * h: return 0.0
    small = img.resize((max(16, int(round(w * 64 / h))), 64), Image.BILINEAR)
    best, best_s, base_s = 0.0, -1.0, None
    for ang in np.arange(-max_deg, max_deg + 1e-6, step):
        r = small.rotate(float(ang), resample=Image.BILINEAR, fillcolor=255)
        s = float((255.0 - np.asarray(r, dtype=np.float32)).sum(1).var())
        if abs(ang) < 1e-9: base_s = s
        if s > best_s: best, best_s = float(ang), s
    return best if base_s and best_s > 1.05 * base_s else 0.0


def deskew_img(img, max_deg=3.0):
    a = estimate_skew(img, max_deg)
    return img.rotate(a, resample=Image.BILINEAR, expand=True, fillcolor=255) if a else img


def preprocess_img(img, key='orig'):
    """Gray PIL image -> preprocessed gray PIL image (still at original resolution)."""
    c = PREP[key]
    if c['flatten']: img = flatten_background(img)
    img = ImageOps.autocontrast(img, cutoff=1)             # same as the original
    if c['deskew']: img = deskew_img(img)
    if c['pad'] > 0:                                       # small white margin so strokes never touch the border
        img = ImageOps.expand(img, border=max(2, int(round(c['pad'] * img.size[1]))), fill=255)
    return img


def to_height(img, stretch=1.0, keep_aspect=False):
    """Resize to height H keeping the aspect ratio. Floats in [0,1].
    Too-wide images: original squeezes them to MAX_W; keep_aspect=True shrinks them and pads with white instead."""
    w, h = img.size
    nw = int(max(8, round(w * H / h * stretch)))
    if nw <= MAX_W:
        return np.asarray(img.resize((nw, H), Image.BILINEAR), dtype=np.float32) / 255.0
    if not keep_aspect:
        return np.asarray(img.resize((MAX_W, H), Image.BILINEAR), dtype=np.float32) / 255.0
    nh = int(max(8, round(H * MAX_W / nw)))
    a = np.asarray(img.resize((MAX_W, nh), Image.BILINEAR), dtype=np.float32) / 255.0
    out = np.ones((H, MAX_W), dtype=np.float32); top = (H - nh) // 2
    out[top:top + nh] = a
    return out


def cb(i, o): return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True)]


class CRNN(nn.Module):
    """YOUR ORIGINAL ARCHITECTURE, unchanged: CNN -> projection -> 2-layer BiLSTM -> linear -> CTC."""
    def __init__(self, nclass, hid=256, drop=0.2):
        super().__init__()
        self.cnn = nn.Sequential(                                   # image -> feature map
            *cb(1, 32), nn.MaxPool2d(2, 2),                        # H/2,  W/2
            *cb(32, 64), nn.MaxPool2d(2, 2),                       # H/4,  W/4  (width is the "time" axis)
            *cb(64, 128), *cb(128, 128), nn.MaxPool2d((2, 1)),     # H/8
            *cb(128, 256), *cb(256, 256), nn.MaxPool2d((2, 1)),    # H/16
            *cb(256, 256), nn.MaxPool2d((2, 1)))                   # H/32
        self.proj = nn.Sequential(nn.Linear(256 * (H // 32), hid), nn.ReLU(True), nn.Dropout(drop))
        self.rnn = nn.LSTM(hid, hid, num_layers=2, bidirectional=True, batch_first=True, dropout=drop)
        self.drop, self.fc = nn.Dropout(drop), nn.Linear(2 * hid, nclass)
    def forward(self, x, widths):
        f = self.cnn(x); B, C, h, T = f.shape
        f = self.proj(f.permute(0, 3, 1, 2).reshape(B, T, C * h))   # one feature vector per strip
        lens = (widths // 4).clamp(1, T).cpu()                      # real (unpadded) strips per image
        out, _ = self.rnn(pack_padded_sequence(f, lens, batch_first=True, enforce_sorted=False))
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=T)
        return self.fc(self.drop(out)), lens

def build_cats(itos_):
    """Category id of every vocabulary symbol (for the optional Khmer structure rule in beam search)."""
    return np.array([CAT_OTHER if s == '<blank>' else _CATMAP.get(khmer_cat(s), CAT_OTHER) for s in itos_], dtype=np.int64)


def greedy_ids(lp):
    """CTC greedy decoding: best symbol per frame, merge repeats, drop blanks."""
    out, prev = [], 0
    for c in lp.argmax(1):
        if c != prev and c != 0: out.append(int(c))
        prev = c
    return out


def _lse(a, b):
    if a < b: a, b = b, a
    return a if b <= NEG_INF else a + math.log1p(math.exp(b - a))


def _violates(cats, last, c):
    """Impossible Khmer sequence? (a) a combining sign with no base letter before it, (b) COENG not followed by a consonant."""
    cc = cats[c]
    if last < 0: return cc in (CAT_DEP, CAT_COENG, CAT_DIAC)
    pc = cats[last]
    if pc == CAT_COENG: return cc not in (CAT_CONS, CAT_INDEP)
    if cc in (CAT_DEP, CAT_COENG, CAT_DIAC): return pc not in (CAT_CONS, CAT_INDEP, CAT_DEP, CAT_DIAC)
    return False


def ctc_beam_search(lp, beam=10, prune=-8.0, cats=None, rule_penalty=0.0):
    """CTC prefix beam search on the SAME model's output (lp = (T, V) log-probabilities, blank = 0). No language model.
    prune: frames ignore symbols with log-prob below this (speed). If `cats` is given, extending a prefix with an
    impossible Khmer sequence costs `rule_penalty` (natural-log units) - a soft rule, not a model."""
    beams = {(): (0.0, NEG_INF)}                      # prefix -> (log P ending in blank, log P ending in non-blank)
    for t in range(lp.shape[0]):
        row = lp[t]
        cand = np.nonzero(row > prune)[0]
        if cand.size == 0: cand = np.array([int(row.argmax())])
        nxt = {}
        for prefix, (pb, pnb) in beams.items():
            ptot = _lse(pb, pnb); last = prefix[-1] if prefix else -1
            for c in cand:
                c = int(c); p = float(row[c])
                if c == 0:
                    e = nxt.get(prefix, (NEG_INF, NEG_INF)); nxt[prefix] = (_lse(e[0], ptot + p), e[1]); continue
                pen = -rule_penalty if (cats is not None and _violates(cats, last, c)) else 0.0
                newp = prefix + (c,)
                if c == last:                              # a repeat only counts as a new symbol after a blank
                    e = nxt.get(prefix, (NEG_INF, NEG_INF)); nxt[prefix] = (e[0], _lse(e[1], pnb + p))
                    e = nxt.get(newp, (NEG_INF, NEG_INF)); nxt[newp] = (e[0], _lse(e[1], pb + p + pen))
                else:
                    e = nxt.get(newp, (NEG_INF, NEG_INF)); nxt[newp] = (e[0], _lse(e[1], ptot + p + pen))
        beams = dict(sorted(nxt.items(), key=lambda kv: -_lse(*kv[1]))[:beam])
    def final(kv):
        s = _lse(*kv[1])
        if cats is not None and kv[0] and cats[kv[0][-1]] == CAT_COENG: s -= rule_penalty   # cannot end on COENG
        return s
    return list(max(beams.items(), key=final)[0])


def decode_one(lp, spec, itos_, cats):
    if spec['type'] == 'greedy': ids = greedy_ids(lp)
    else:
        rp = spec.get('rule_penalty', 0.0)
        ids = ctc_beam_search(lp, spec.get('width', 10), spec.get('prune', -8.0), cats if rp > 0 else None, rp)
    return ''.join(itos_[i] for i in ids)


class Recognizer:
    """Load the saved package and read a cropped line image: Recognizer('<final_model dir>').read('line.png')"""
    def __init__(self, model_dir, device=None):
        d = Path(model_dir)
        with open(d / 'config.json', encoding='utf-8') as f:
            cfg = json.load(f)
        with open(d / 'vocab.json', encoding='utf-8') as f:
            self.itos = json.load(f)['itos']
        assert cfg['H'] == H and cfg['MAX_W'] == MAX_W, 'image size settings differ from the saved model'
        self.dev = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        a = cfg['architecture']; self.model = CRNN(len(self.itos), hid=a['hid'], drop=a['drop']).to(self.dev)
        self.model.load_state_dict(torch.load(d / 'model.pt', map_location=self.dev, weights_only=True)); self.model.eval()
        self.prep, self.decode, self.cats = cfg['preprocessing']['prep'], cfg['decoding'], build_cats(self.itos)
    @torch.no_grad()
    def read(self, image, decode=None):
        g = preprocess_img(open_gray(image), self.prep)
        arr = to_height(g, 1.0, PREP[self.prep]['keep_aspect'])
        x = torch.from_numpy((arr - 0.5) / 0.5)[None, None].to(self.dev); w = torch.tensor([arr.shape[1]])
        Wp = int(math.ceil(arr.shape[1] / 4) * 4)
        if Wp > x.shape[3]: x = torch.cat([x, torch.ones(1, 1, H, Wp - x.shape[3], device=self.dev)], 3)
        logits, lens = self.model(x, w)
        lp = logits.float().log_softmax(2)[0, :int(lens[0])].cpu().numpy()
        return decode_one(lp, decode or self.decode, self.itos, self.cats)

if __name__ == '__main__':
    import sys
    r = Recognizer(Path(__file__).parent)
    for p in sys.argv[1:]: print(p, '->', r.read(p))
