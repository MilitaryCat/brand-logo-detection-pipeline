#!/usr/bin/env python3
"""
YOLO Logo Detector — молниеносный инференс на GPU.
Одна модель находит все логотипы за один проход.

Использование:
    python detect_logo_yolo.py input.xlsx --model logo_detector.pt -o result.xlsx

По умолчанию: CLIP-дедуп включён, колонка «ID изобр.» добавляется.
Отключить: --no-image-id

Скорость на RTX 3060 Ti: ~5-10 мс/изображение
"""

import argparse, json, os, sys, time
import pickle, hashlib, re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import subprocess

def _ensure(pkg, mod=None):
    if mod is None:
        mod = pkg.split('==')[0].split('>=')[0]
    try:
        __import__(mod)
    except ImportError:
        # Автоустановка недостающих пакетов
        print(f"  Installing {pkg}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-warn-script-location", pkg])

_ensure("numpy")
_ensure("requests")
_ensure("opencv-python", "cv2")
_ensure("openpyxl")
_ensure("ultralytics")

import cv2, numpy as np, requests
from ultralytics import YOLO
from openpyxl import load_workbook
from openpyxl.styles import PatternFill, Font

# ─── Конфигурация ─────────────────────────────────────────────
IMGSZ = 960           # размер изображения для инференса (выше = видит мельче)
CONF_THRESHOLD = 0.25
BATCH_SIZE = 1000
MAX_WORKERS = 6
IMAGE_COL = 2
DOWNLOAD_TIMEOUT = 12
MAX_DIM = 1600      # макс. размер скачанного изображения (больше = больше деталей)

GREEN = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
RED = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
YELLOW = PatternFill(start_color="FFFFCC", end_color="FFFFCC", fill_type="solid")
GRAY = PatternFill(start_color="D9D9D9", end_color="D9D9D9", fill_type="solid")
HEADER = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
HF = Font(color="FFFFFF", bold=True)

_download_errors = []  # сбор ошибок загрузки для диагностики
_session = None
_model = None
_class_names = None

# ─── Проверка совместимости (OCR + нечёткий матч) ─────────
CHECK_COMPAT = False
COMPAT_CFG = None
COMPAT_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "compat_keywords.json")
_ocr_reader = None

_COMPAT_DEFAULT = {
    "enabled": True,
    "threshold": 0.82,      # похожесть для нечёткого матча корней
    "roots": [              # корни — ловятся нечётко (опечатки OCR прощаются)
        "совместим", "подход", "аналог", "замен", "неоригинал",
        "compatible", "replacement"
    ],
    "phrases": [            # фразы — точная подстрока (для коротких/рискованных слов)
        "для модели", "подходит для", "совместим с", "compatible with", "replacement for"
    ]
}

def load_compat_config(path=None):
    """Загрузить/создать конфиг слов совместимости."""
    global COMPAT_CFG
    path = path or COMPAT_CONFIG_PATH
    if os.path.exists(path):
        try:
            with open(path, encoding='utf-8') as f:
                COMPAT_CFG = {**_COMPAT_DEFAULT, **json.load(f)}
        except Exception as e:
            print(f"  ⚠️ compat config: {e} — дефолт")
            COMPAT_CFG = dict(_COMPAT_DEFAULT)
    else:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(_COMPAT_DEFAULT, f, ensure_ascii=False, indent=2)
        COMPAT_CFG = dict(_COMPAT_DEFAULT)
        print(f"  📝 Создан конфиг слов: {path}")
    return COMPAT_CFG

def _norm_compat(s):
    """Нормализация: нижний регистр, латиница→кириллица-двойники, цифры→буквы."""
    import re
    s = s.lower()
    trans = str.maketrans({
        'c':'с','o':'о','a':'а','p':'р','e':'е','x':'х','y':'у','k':'к',
        'm':'м','t':'т','h':'н','b':'в','0':'о','3':'з','4':'ч'
    })
    s = s.translate(trans)
    return re.sub(r'[^a-zа-я0-9 ]', '', s)

def _get_ocr():
    global _ocr_reader
    if _ocr_reader is None:
        _ensure("easyocr")
        import easyocr
        try:
            import torch
            use_gpu = torch.cuda.is_available()
        except Exception:
            use_gpu = False
        dev = "GPU" if use_gpu else "CPU"
        print(f"  🔍 Загружаю EasyOCR (ru+en, {dev})...")
        _ocr_reader = easyocr.Reader(['ru', 'en'], gpu=use_gpu, verbose=False)
    return _ocr_reader

def check_compat(img_bgr):
    """OCR + нечёткий матч слов совместимости → (bool, матч-слово)."""
    if not COMPAT_CFG or not COMPAT_CFG.get("enabled"):
        return False, ""
    from difflib import SequenceMatcher
    try:
        reader = _get_ocr()
        parts = reader.readtext(img_bgr, detail=0)
    except Exception:
        return False, ""
    text = _norm_compat(" ".join(parts))          # с пробелами (для фраз)
    solid = text.replace(" ", "")                  # без пробелов (для корней)
    thr = COMPAT_CFG.get("threshold", 0.82)
    # 1) фразы — точная подстрока
    for ph in COMPAT_CFG.get("phrases", []):
        if _norm_compat(ph) in text:
            return True, ph
    # 2) корни — подстрока или нечёткое скользящее окно
    for root in COMPAT_CFG.get("roots", []):
        rn = _norm_compat(root)
        if len(rn) < 3:
            continue
        if rn in solid:                            # подстрока покрывает все окончания
            return True, root
        if len(rn) >= 5:                           # нечётко только для длинных
            L = len(rn)
            for i in range(len(solid) - L + 1):
                if SequenceMatcher(None, rn, solid[i:i+L]).ratio() >= thr:
                    return True, root
    return False, ""


# ─── Проверка бренда по OCR ─────────
CHECK_BRAND = False
BRAND_CFG = None
NORMALIZE_OCR = False   # вычищать не-буквенно-цифровые символы (br:and → BRAND)
BOX_PAD = 0.15          # расширение YOLO-бокса для OCR (доля от размера бокса)
EXCLUDE_TEXTS = []      # найден вместе с брендом → отклонить (напр. «совместим»)
BRAND_TEXTS = []        # искомые бренды (из project.json, поле brand)

def _parse_brands(src):
    """Бренды для OCR: принимает список или строку через запятую."""
    if isinstance(src, (list, tuple)):
        return [str(b).strip().upper() for b in src if str(b).strip()]
    return [b.strip().upper() for b in str(src).split(',') if b.strip()]


def load_brand_config(model_path=None, config_path=None):
    """Загрузить настройки OCR-проверки бренда.

    Ищет секцию `ocr` (НЕЗАВИСИМУЮ от YOLO-поля `brand`) в:
      1) явном config_path
      2) `<модель>.json` или `project.json` рядом с моделью — секция ocr
         ищется в ЛЮБОМ из них (приоритет: `<модель>.json` → project.json).
    Поля секции ocr: brands, exclude, normalize_ocr, box_pad.
    Только для явного config_path читаются верхнеуровневые brand/exclude/..."""
    global BRAND_CFG, NORMALIZE_OCR, BOX_PAD, EXCLUDE_TEXTS, BRAND_TEXTS
    path = None
    cfg = {}
    if config_path and os.path.exists(config_path):
        path = config_path
        try:
            with open(path, encoding='utf-8') as f:
                cfg = json.load(f)
            print(f"  📄 Настройки OCR-бренда: {path}")
        except Exception as e:
            print(f"  ⚠️ brand config: {e} — дефолт")
            cfg = {}
    elif model_path:
        model_abs = os.path.abspath(model_path)
        candidates = [
            os.path.splitext(model_abs)[0] + '.json',   # <модель>.json (классы)
            os.path.join(os.path.dirname(model_abs), "project.json"),
        ]
        # Ищем секцию ocr в ЛЮБОМ из конфигов (иначе <модель>.json без ocr затмит project.json)
        for cand in candidates:
            if not os.path.exists(cand):
                continue
            try:
                with open(cand, encoding='utf-8') as f:
                    _c = json.load(f)
            except Exception:
                continue
            if isinstance(_c.get('ocr'), dict):
                cfg = _c; path = cand
                break
        # Если секции ocr нет нигде — берём первый существующий конфиг (для отчёта)
        if path is None:
            for cand in candidates:
                if os.path.exists(cand):
                    path = cand
                    try:
                        with open(cand, encoding='utf-8') as f:
                            cfg = json.load(f)
                    except Exception:
                        cfg = {}
                    break
        if path:
            print(f"  📄 Настройки OCR-бренда: {path}")
    BRAND_CFG = cfg
    # Секция ocr (приоритет) → верхний уровень ТОЛЬКО для явного Paddle-конфига
    ocr = cfg.get('ocr', {}) if isinstance(cfg.get('ocr'), dict) else {}
    if ocr:
        brands_src = ocr.get('brands', '')
        exclude_src = ocr.get('exclude', '')
        norm_src = ocr.get('normalize_ocr', NORMALIZE_OCR)
        pad_src = ocr.get('box_pad', BOX_PAD)
    elif config_path:
        brands_src = cfg.get('brand', '')
        exclude_src = cfg.get('exclude', '')
        norm_src = cfg.get('normalize_ocr', NORMALIZE_OCR)
        pad_src = cfg.get('ocr_box_pad', BOX_PAD)
    else:
        brands_src = ''; exclude_src = ''
        norm_src = NORMALIZE_OCR; pad_src = BOX_PAD
    BRAND_TEXTS = _parse_brands(brands_src)
    NORMALIZE_OCR = bool(norm_src)
    BOX_PAD = float(pad_src)
    EXCLUDE_TEXTS = [x.strip().upper() for x in str(exclude_src).split(',') if x.strip()]
    if BRAND_TEXTS:
        print(f"  Brands (OCR): {', '.join(BRAND_TEXTS)}")
    else:
        print(f"  ⚠️ Brands (OCR): пусто — укажи ocr.brands в конфиге или --brand")
    if EXCLUDE_TEXTS:
        print(f"  Exclude: {', '.join(EXCLUDE_TEXTS)}")
    print(f"  normalize_ocr={NORMALIZE_OCR} | box_pad={BOX_PAD}")
    return cfg


def _edit_distance(s1, s2):
    """Расстояние Левенштейна."""
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    if len(s2) == 0:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr = [i + 1]
        for j, c2 in enumerate(s2):
            cost = 0 if c1 == c2 else 1
            curr.append(min(curr[j] + 1, prev[j + 1] + 1, prev[j] + cost))
        prev = curr
    return prev[-1]


_FUZZY_MAP = str.maketrans({
    'Q': 'O', '0': 'O', '1': 'I', '5': 'S', '8': 'B',
    '6': 'G', '2': 'Z', '4': 'A',
})

def _fuzzy_normalize(s):
    """Фонетическая нормализация типичных ошибок OCR (фолбэк)."""
    return s.translate(_FUZZY_MAP)


def _sliding_window_match(word, text, max_dist=2):
    """Нечёткое совпадение `word` с любой подстрокой `text` скользящим окном."""
    wlen = len(word); tlen = len(text)
    if wlen < 3 or tlen < 3:
        return 999
    wlen_min = max(3, wlen - 3)
    wlen_max = min(tlen, wlen + 3)
    word_fuzzy = _fuzzy_normalize(word)
    best = 999
    for win_len in range(wlen_min, wlen_max + 1):
        for start in range(0, tlen - win_len + 1):
            window = text[start:start + win_len]
            d = _edit_distance(word, window)
            if d < best: best = d
            d = _edit_distance(word_fuzzy, _fuzzy_normalize(window))
            if d < best: best = d
    return best if best <= max_dist else 999


_CYR_FOLD = str.maketrans({
    'А': 'A', 'В': 'B', 'Е': 'E', 'Ё': 'E', 'К': 'K', 'М': 'M', 'Н': 'H',
    'О': 'O', 'Р': 'P', 'С': 'C', 'Т': 'T', 'У': 'Y', 'Х': 'X',
})


def _normalize_ocr_text(t):
    """UPPER + убрать пробелы (+ не-буквенно-цифровые, если NORMALIZE_OCR).
    Сворачивает кириллические омоглифы в латиницу (OCR читает T как Т, C как С…)."""
    t = t.upper().replace(' ', '')
    if NORMALIZE_OCR:
        t = re.sub(r'[^A-ZА-Я0-9]', '', t)
    t = t.translate(_CYR_FOLD)
    return t


def _word_matches_single(word, text):
    """Совпадение одного слова с одним OCR-текстом. Возвращает (найдено, ред_расстояние)."""
    word = _normalize_ocr_text(word)
    wlen = len(word)
    if wlen == 0:
        return False, 999
    best_dist = 999
    # точная подстрока
    if wlen >= 5:
        max_len = max(int(wlen * 2.5), wlen + 3)
        if word in text and len(text) <= max_len:
            return True, 0
    # нечёткий префикс
    prefix = word[:3]
    if text.startswith(prefix) and abs(len(text) - wlen) <= 3 and len(text) <= max(12, wlen + 4):
        t_prefix = text[:wlen]
        max_d = 0 if wlen <= 5 else wlen // 4
        d = _edit_distance(word, t_prefix)
        if d <= max_d and d < best_dist:
            best_dist = d
    # редакционное расстояние — адаптивный порог
    if wlen >= 4:
        max_dist = 1 if wlen <= 5 else 2
        if len(text) >= 4 and abs(len(text) - wlen) <= max_dist:
            d = _edit_distance(word, text)
            if d <= max_dist and d < best_dist:
                best_dist = d
    # скользящее окно
    if wlen >= 4:
        max_dist = 1 if wlen <= 5 else 2
        if len(text) >= wlen:
            d = _sliding_window_match(word, text, max_dist)
            if d < best_dist: best_dist = d
        if len(text) >= max(4, wlen - 2) and len(text) < wlen and wlen >= 7:
            brand_prefix = word[:len(text)]
            length_penalty = wlen - len(text)
            d = _edit_distance(text, brand_prefix) + length_penalty
            if d <= max_dist and d < best_dist: best_dist = d
            d = _edit_distance(_fuzzy_normalize(text), _fuzzy_normalize(brand_prefix)) + length_penalty
            if d <= max_dist and d < best_dist: best_dist = d
    if best_dist < 999:
        return True, best_dist
    return False, 999


def _brand_matches_texts(brand, norm_texts, raw_texts):
    """Совпадение бренда (одно/многословного) с OCR-текстами кропа.
    Возвращает (найдено, лучший_OCR_текст, ред_расстояние)."""
    brand_nospace = _normalize_ocr_text(brand)
    if not brand_nospace:
        return False, '', 999
    pairs = list(zip(norm_texts, raw_texts))
    if ' ' in brand:
        words = [w for w in brand.split() if len(w) >= 3] or brand.split()
        # склеенная форма (напр. BRANDNAME против текста OCR)
        for n, r in pairs:
            if abs(len(n) - len(brand_nospace)) <= 2:
                d = _edit_distance(brand_nospace, n)
                if d <= 2:
                    return True, r, d
            d = _sliding_window_match(brand_nospace, n, 2)
            if d < 999:
                return True, r, d
        # по отдельным словам (все должны совпасть)
        total = 0
        matched_raw = []
        for wd in words:
            best_d = 999; best_r = ''
            for n, r in pairs:
                m, d = _word_matches_single(wd, n)
                if m and d < best_d:
                    best_d = d; best_r = r
            if best_d == 999:
                return False, '', 999
            total += best_d
            if best_r: matched_raw.append(best_r)
        return True, ' '.join(matched_raw) or brand, total
    # однословный бренд
    best_d = 999; best_r = ''
    for n, r in pairs:
        m, d = _word_matches_single(brand, n)
        if m and d < best_d:
            best_d = d; best_r = r
    if best_d < 999:
        return True, best_r or brand, best_d
    return False, '', 999


def ocr_crop_texts(crop_bgr):
    """OCR текста из кропа (расширенного YOLO-бокса). Возвращает список строк."""
    if max(crop_bgr.shape[:2]) < 100:
        crop_bgr = cv2.resize(crop_bgr, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    try:
        reader = _get_ocr()
        parts = reader.readtext(crop_bgr, detail=0)
        return [str(p) for p in parts if str(p).strip()]
    except Exception:
        return []


def _match_brands(norm_texts, raw_texts):
    """Проверить OCR-тексты против ВСЕХ брендов из BRAND_TEXTS.
    Возвращает (найдено, совпавшие_бренды, мин_ред_расстояние)."""
    found_texts = []
    best_dist = 999
    for brand in BRAND_TEXTS:
        m, best_ocr, d = _brand_matches_texts(brand, norm_texts, raw_texts)
        if m:
            found_texts.append(brand)
            if d < best_dist:
                best_dist = d
    return len(found_texts) > 0, found_texts, best_dist


def _best_ocr_for(raw_texts, matched):
    """Найти OCR-текст, ближайший к любому из совпавших брендов (для показа)."""
    best = ''; best_d = 999
    for t in raw_texts:
        tn = _normalize_ocr_text(t)
        for b in matched:
            d = _edit_distance(_normalize_ocr_text(b), tn)
            if d < best_d:
                best_d = d; best = t
    return best


def check_brand_in_region(scene_bgr, boxes):
    """OCR-проверка брендов (из BRAND_TEXTS) внутри объединённого YOLO-региона.
    Один OCR-проход на изображение: кроп = union всех расширенных YOLO-боксов.
    Возвращает (status, det): status ∈ {'ДА','СЕРАЯ ЗОНА','НЕТ'}.
    Серая зона — только если бренд найден искажённо/неполно (edit_dist > 0)."""
    h, w = scene_bgr.shape[:2]
    if not boxes:
        return 'НЕТ', 'нет боксов'
    x1 = min(b[0] for b in boxes); y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes); y2 = max(b[3] for b in boxes)
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    pad_x = int(bw * BOX_PAD); pad_y = int(bh * BOX_PAD)
    ex1 = max(0, x1 - pad_x); ey1 = max(0, y1 - pad_y)
    ex2 = min(w, x2 + pad_x); ey2 = min(h, y2 + pad_y)
    crop = scene_bgr[ey1:ey2, ex1:ex2]
    texts = ocr_crop_texts(crop)
    raw = [t.strip() for t in texts if t.strip()]
    norm_texts = [_normalize_ocr_text(t) for t in raw]
    norm_texts = [t for t in norm_texts if t]
    # исключаемый текст → отклонить находку
    for ex in EXCLUDE_TEXTS:
        exn = _normalize_ocr_text(ex)
        if exn and any(exn in t for t in norm_texts):
            return 'НЕТ', f"OCR=excluded({ex})"
    found, matched, edit_dist = _match_brands(norm_texts, raw)
    if found:
        best_ocr = _best_ocr_for(raw, matched) or (matched[0] if matched else '?')
        bl = '/'.join(matched)
        if edit_dist == 0:
            return 'ДА', f"OCR=({bl})({best_ocr})"
        return 'СЕРАЯ ЗОНА', f"OCR~({bl})({best_ocr}) dist={edit_dist} (искажён/неполный)"
    # бренд не найден — в колонку только то, что прочитал OCR
    if raw:
        return 'НЕТ', ' '.join(raw)[:80]
    return 'НЕТ', 'нет текста'

def _get_session():
    global _session
    if _session is None:
        _session = requests.Session()
        _session.headers.update({'User-Agent': 'Mozilla/5.0 (compatible; LogoYOLO/1.0)'})
        # Отключить предупреждения SSL для старых версий urllib3
        import urllib3
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    return _session

def download(url):
    try:
        r = _get_session().get(url, timeout=DOWNLOAD_TIMEOUT, verify=False)
        if r.status_code != 200:
            _download_errors.append(f'{r.status_code}')
            return None
        arr = np.frombuffer(r.content, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None: return None
        h, w = img.shape[:2]
        if max(h, w) > MAX_DIM:
            s = MAX_DIM / max(h, w); img = cv2.resize(img, (int(w*s), int(h*s)))
        return img
    except Exception as e:
        _download_errors.append(str(e)[:80])
        return None

def _get_download_errors():
    """Показать сводку ошибок загрузки."""
    if not _download_errors:
        return ""
    from collections import Counter
    c = Counter(_download_errors)
    lines = [f"  Ошибки загрузки:"]
    for err, count in c.most_common(5):
        lines.append(f"    ×{count}: {err}")
    _download_errors.clear()
    return '\n'.join(lines)

# ─── CLIP-дедуп и присвоение image_id ─────────────────────────
_clip_model = None
_clip_preprocess = None
_clip_device = None

def _load_clip_dedup():
    """Загрузить CLIP ViT-B/32 (с автоустановкой)."""
    global _clip_model, _clip_preprocess, _clip_device
    if _clip_model is not None:
        return
    _ensure("torch")
    _ensure("torchvision")
    _ensure("git+https://github.com/openai/CLIP.git", "clip")
    _ensure("Pillow", "PIL")

    import torch as _t
    import clip as _c

    _clip_device = "cuda" if _t.cuda.is_available() else "cpu"
    print(f"  Загружаю CLIP ViT-B/32 на {_clip_device.upper()}...")
    _clip_model, _clip_preprocess = _c.load("ViT-B/32", device=_clip_device, jit=False)
    _clip_model.eval()
    print(f"  CLIP готов")


CLIP_ENC_BATCH = 256        # сколько фото кодировать за раз
CLIP_SIM_BLOCK = 2000       # размер блока для матрицы сходства

def _clip_encode_batch(images_dict, verbose=True):
    """
    Кодирует {row_id: numpy_bgr} → {row_id: numpy_embedding_512}
    Обрабатывает батчами по CLIP_ENC_BATCH, освобождая GPU-память.
    """
    import torch as _t
    from PIL import Image as _PIL_Image

    rows = list(images_dict.keys())
    n = len(rows)
    embeddings_data = {}

    for b_start in range(0, n, CLIP_ENC_BATCH):
        b_end = min(b_start + CLIP_ENC_BATCH, n)
        tensors = []
        for ri in rows[b_start:b_end]:
            bgr = images_dict[ri]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil = _PIL_Image.fromarray(rgb)
            tensors.append(_clip_preprocess(pil))
        batch = _t.stack(tensors).to(_clip_device)
        with _t.no_grad():
            emb = _clip_model.encode_image(batch)
            emb = emb / emb.norm(dim=-1, keepdim=True)
        emb_np = emb.cpu().numpy().astype('float32')
        for i, ri in enumerate(rows[b_start:b_end]):
            embeddings_data[ri] = emb_np[i]
        if verbose and n > CLIP_ENC_BATCH:
            print(f"    CLIP-кодирование: {b_end}/{n}", flush=True)

    return embeddings_data


def _clip_dedup_from_embeddings(embeddings_data, ordered_keys,
                                 threshold=0.999, verbose=True):
    """
    Дедупликация по предвычисленным эмбеддингам.
    Матрица сходства строится блоками CLIP_SIM_BLOCK×N (без полной n×n в памяти).
    ordered_keys: список row_id в порядке индексации Union-Find.
    Возвращает {row_id: image_id (int, 1-based)}
    """
    import numpy as _np

    n = len(ordered_keys)
    if n == 0:
        return {}
    if n == 1:
        return {ordered_keys[0]: 1}

    # Собираем матрицу эмбеддингов (N, 512) — ~2KB на фото вместо ~200KB картинки
    emb = _np.empty((n, 512), dtype='float32')
    for idx, ri in enumerate(ordered_keys):
        emb[idx] = embeddings_data[ri]

    # Union-Find
    parent = list(range(n))

    def _find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a, b):
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb

    # Блочное сравнение: блок × вся матрица, без полной n×n
    for i in range(0, n, CLIP_SIM_BLOCK):
        i_end = min(i + CLIP_SIM_BLOCK, n)
        block = emb[i:i_end]               # (BLOCK, 512)
        sim = block @ emb.T                # (BLOCK, N) — не N×N
        rows, cols = _np.where(sim >= threshold)
        for ri, ci in zip(rows, cols):
            global_i = i + ri
            if global_i != ci:
                _union(global_i, ci)
        if verbose and n > CLIP_SIM_BLOCK:
            print(f"    CLIP-дедуп: {i_end}/{n}", flush=True)

    root_to_gid = {}
    image_ids = {}
    for idx, ri in enumerate(ordered_keys):
        root = _find(idx)
        if root not in root_to_gid:
            root_to_gid[root] = len(root_to_gid) + 1  # 1-based
        image_ids[ri] = root_to_gid[root]

    return image_ids


def _clip_image_id(downloaded, positive_rows, threshold=0.999):
    """
    CLIP-дедуп (батчевый): кодирование подбатчами + блочная матрица сходства.
    downloaded: {row_id: numpy_bgr_array}
    positive_rows: список row_id «ДА»
    Возвращает {row_id: image_id (int, 1-based)}
    """
    pos_rows = [ri for ri in positive_rows if ri in downloaded]
    if len(pos_rows) <= 1:
        return {ri: 1 for ri in pos_rows}

    _load_clip_dedup()
    print(f"\n  🔬 CLIP-дедуп: {len(pos_rows)} позитивов...")

    # Фаза 1: кодирование батчами по CLIP_ENC_BATCH
    images_subset = {ri: downloaded[ri] for ri in pos_rows}
    embeddings_data = _clip_encode_batch(images_subset, verbose=True)

    if not embeddings_data:
        return {}

    # Фаза 2: дедуп (блочная матрица сходства)
    image_ids = _clip_dedup_from_embeddings(
        embeddings_data, pos_rows, threshold=threshold, verbose=True)

    unique_groups = len(set(image_ids.values()))
    dup_count = len(pos_rows) - unique_groups
    print(f"  🔬 Уникальных групп: {unique_groups} | Дубликатов: {dup_count}")

    return image_ids


def _file_hash(path):
    """SHA-256 входного файла (для сверки чекпоинта)."""
    try:
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(65536), b''):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return ""

def _save_checkpoint(path, results, compat_results, input_hash, input_file, brand_results=None):
    """Атомарно сохранить чекпоинт (pickle).
    Явно удаляет старый файл перед заменой — нужно для Google Drive FUSE,
    где os.replace() не всегда перезаписывает целевой файл."""
    data = {
        "results": results,
        "compat_results": compat_results,
        "brand_results": brand_results or {},
        "meta": {"input_hash": input_hash, "input_file": input_file},
    }
    tmp = path + ".tmp"
    try:
        # Удаляем предыдущий .tmp (мог остаться после краша)
        if os.path.exists(tmp):
            try: os.remove(tmp)
            except Exception: pass
        with open(tmp, 'wb') as f:
            pickle.dump(data, f, protocol=4)
        # Явно удаляем старый файл (GDrive FUSE не всегда перезаписывает)
        if os.path.exists(path):
            try: os.remove(path)
            except Exception: pass
        os.replace(tmp, path)
    except Exception as e:
        print(f"    ⚠️ чекпоинт не сохранён: {e}", flush=True)

def _load_checkpoint(path, input_hash):
    """Загрузить чекпоинт, если он от того же входного файла."""
    if not os.path.exists(path):
        return {}, {}, {}
    try:
        with open(path, 'rb') as f:
            data = pickle.load(f)
        meta = data.get("meta", {})
        ch = meta.get("input_hash", "")
        if ch and input_hash and ch != input_hash:
            print(f"  ⏭ Чекпоинт от другого файла — игнорирую", flush=True)
            return {}, {}, {}
        return (data.get("results", {}) or {}, data.get("compat_results", {}) or {},
                data.get("brand_results", {}) or {})
    except Exception as e:
        print(f"  ⚠️ чекпоинт не прочитан: {e}", flush=True)
        return {}, {}, {}

def load_model(model_path):
    global _model, _class_names
    print(f"  Загружаю модель: {model_path}")
    t0 = time.time()
    _model = YOLO(model_path)
    print(f"  Готово ({time.time()-t0:.1f}s)")

    # Имена классов
    cfg_path = os.path.splitext(model_path)[0] + '.json'
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding='utf-8') as f:
            _class_names = json.load(f).get('classes', None)
    if _class_names is None:
        _class_names = [_model.names.get(i, str(i)) for i in range(len(_model.names))]
    print(f"  Классы: {_class_names}")
    return _model

def detect(scene_bgr):
    """Возвращает список находок: [(class_name, confidence, x1,y1,x2,y2), ...]"""
    if _model is None: return []
    results = _model(scene_bgr, conf=CONF_THRESHOLD, imgsz=IMGSZ, verbose=False)
    detections = []
    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cls_name = _class_names[cls_id] if cls_id < len(_class_names) else str(cls_id)
            detections.append((cls_name, conf, x1, y1, x2, y2))
    return detections

def process_excel(input_path, model_path, output_path=None, max_images=None,
                  autosave_every=0, resume=False, checkpoint_path=None,
                  image_id=True):
    print(f"\n{'='*50}")
    print(f"  LOGO DETECTOR YOLO")
    print(f"  Модель: {Path(model_path).name}")
    print(f"{'='*50}\n")

    load_model(model_path)

    if output_path is None:
        output_path = os.path.splitext(input_path)[0] + '_yolo.xlsx'
    input_hash = _file_hash(input_path)
    if checkpoint_path is None:
        # Хэш входного файла в имени → разные Excel → разные чекпоинты
        short_hash = input_hash[:8] if input_hash else ""
        checkpoint_path = os.path.splitext(output_path)[0] + f'_{short_hash}.checkpoint.pkl'

    wb = load_workbook(input_path)
    ws = wb.active

    urls = [(r, str(ws.cell(row=r, column=IMAGE_COL).value))
            for r in range(2, ws.max_row+1)
            if ws.cell(row=r, column=IMAGE_COL).value
            and str(ws.cell(row=r, column=IMAGE_COL).value).startswith('http')]
    if max_images: urls = urls[:max_images]

    # Дедупликация
    url_map = {}
    for ri, url in urls:
        url_map.setdefault(url, []).append(ri)
    unique = list(url_map.items())
    dup_saved = len(urls) - len(unique)
    if dup_saved:
        print(f"  {len(urls)} URL → {len(unique)} уникальных (-{dup_saved} дублей)")

    print(f"  Изображений: {len(unique)}")

    # Колонки результатов
    c_found = ws.max_column + 1; c_conf = c_found + 1
    c_class = c_conf + 1; c_bbox = c_class + 1
    heads = [(c_found,"Лого"),(c_conf,"Confidence"),(c_class,"Класс"),(c_bbox,"BBox")]
    c_compat = None
    if CHECK_COMPAT:
        c_compat = c_bbox + 1
        heads.append((c_compat, "Совместимость"))
    c_brand_ocr = None; c_brand_txt = None
    if CHECK_BRAND:
        c_brand_ocr = (c_compat if c_compat is not None else c_bbox) + 1
        c_brand_txt = c_brand_ocr + 1
        heads.append((c_brand_ocr, "OCR бренд"))
        heads.append((c_brand_txt, "OCR текст"))
    c_maxconf = (c_brand_txt if c_brand_txt is not None else
                 (c_compat if c_compat is not None else c_bbox)) + 1
    heads.append((c_maxconf, "MaxConf"))
    c_image_id = None
    if image_id:
        c_image_id = c_maxconf + 1
        heads.append((c_image_id, "ID изобр."))
    for c, n in heads:
        cell = ws.cell(row=1,column=c); cell.value = n; cell.fill = HEADER; cell.font = HF

    results = {}; compat_results = {}; brand_results = {}; found = 0; errored = 0
    positive_embeddings = {}  # {row_id: numpy_embedding_512} — накопление для CLIP-дедупа
    positive_order = []        # порядок row_id для Union-Find
    positive_imgs_batch = {}   # временный буфер картинок в рамках батча

    # ── RESUME: восстановить из чекпоинта ──
    if resume:
        results, compat_results, brand_results = _load_checkpoint(checkpoint_path, input_hash)
        if results:
            found = sum(1 for v in results.values() if v[0] == "ДА")
            print(f"  🔄 Resume: {len(results)} готово (найдено {found}) — продолжаю")

    # Пропускаем уже обработанные (если first-row в results)
    pending = [(url, rows) for url, rows in unique if rows[0] not in results]
    if len(pending) < len(unique):
        print(f"  Осталось обработать: {len(pending)} / {len(unique)}")

    t0 = time.time()
    done = len(unique) - len(pending)
    since_save = 0

    for batch_num in range((len(pending) + BATCH_SIZE - 1) // BATCH_SIZE):
        b_start = batch_num * BATCH_SIZE
        b_end = min(b_start + BATCH_SIZE, len(pending))
        b_urls = pending[b_start:b_end]

        # Загрузка
        downloaded = {}
        dl = [(rows[0], url) for url, rows in b_urls]
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futures = {ex.submit(download, url): ri for ri, url in dl}
            for i, f in enumerate(as_completed(futures)):
                ri = futures[f]; img = f.result()
                if img is not None:
                    downloaded[ri] = img
                else:
                    results[ri] = ("ERROR", "", "", "")
                    errored += 1
                if (i+1) % 200 == 0:
                    print(f"    Загрузка: {i+1}/{len(dl)}", flush=True)

        print(f"    Загружено: {len(downloaded)} (ошибок: {len(dl)-len(downloaded)})", flush=True)

        # YOLO инференс (фаза 1: быстрая детекция)
        ocr_queue = []   # позитивы для OCR-проверки совместимости
        brand_queue = [] # позитивы для OCR-проверки бренда в боксах
        for ri, scene in downloaded.items():
            try:
                dets = detect(scene)
                if dets:
                    found += 1
                    by_cls = {}
                    counts = {}
                    for (cn, cf, bx1, by1, bx2, by2) in dets:
                        counts[cn] = counts.get(cn, 0) + 1
                        if cn not in by_cls or cf > by_cls[cn][0]:
                            by_cls[cn] = (cf, bx1, by1, bx2, by2)
                    ordered = sorted(by_cls.items(), key=lambda kv: -kv[1][0])
                    cls_str = ", ".join(
                        f"{cn}\u00d7{counts[cn]}" if counts[cn] > 1 else cn
                        for cn, _v in ordered)
                    conf_str = ", ".join(f"{cn}:{v[0]:.2f}" for cn, v in ordered)
                    bbox_str = "; ".join(
                        f"{v[1]},{v[2]},{v[3]-v[1]},{v[4]-v[2]}" for cn, v in ordered)
                    results[ri] = ("ДА", conf_str, cls_str, bbox_str)
                    if image_id:
                        positive_imgs_batch[ri] = scene  # картинка в буфер батча
                    if CHECK_COMPAT:
                        ocr_queue.append((ri, scene))
                    if CHECK_BRAND:
                        boxes = [(bx1, by1, bx2, by2) for (_cn, _cf, bx1, by1, bx2, by2) in dets]
                        brand_queue.append((ri, scene, boxes))
                else:
                    results[ri] = ("НЕТ", "", "", "")
            except Exception as e:
                results[ri] = ("ERROR", "", str(e)[:100], "")
                errored += 1

        # Кодируем CLIP-эмбеддинги позитивов батча (освобождаем картинки)
        if image_id and positive_imgs_batch:
            _load_clip_dedup()
            batch_emb = _clip_encode_batch(positive_imgs_batch, verbose=False)
            positive_embeddings.update(batch_emb)
            positive_order.extend(positive_imgs_batch.keys())
        positive_imgs_batch.clear()

        # Сводка YOLO по батчу (печатается ДО OCR)
        done = len(unique) - len(pending) + b_end
        elapsed = time.time() - t0
        proc_now = b_end
        eta = elapsed / proc_now * (len(pending) - proc_now) if proc_now > 0 else 0
        err_info = _get_download_errors()
        print(f"    [{done}/{len(unique)}] YOLO → найдено: {found} | {elapsed:.0f}s | ~{eta:.0f}s",
              flush=True)
        if err_info:
            print(err_info, flush=True)

        # Фаза 2: OCR-проверка совместимости на позитивах (с прогрессом)
        if CHECK_COMPAT and ocr_queue:
            nq = len(ocr_queue)
            print(f"    🔍 OCR совместимости: {nq} позитивов...", flush=True)
            step = max(25, nq // 10)   # печатать ~10 раз за батч, но не чаще чем каждые 25
            t_ocr = time.time()
            for k, (ri, scene) in enumerate(ocr_queue, 1):
                ok, kw = check_compat(scene)
                compat_results[ri] = ("да" if ok else "нет", kw)
                if k % step == 0 or k == nq:
                    sp = (time.time() - t_ocr) / k * 1000
                    print(f"       OCR: {k}/{nq}  ({sp:.0f}мс/фото)", flush=True)

        # Фаза 3: OCR-проверка бренда (1 проход/фото, регион = union боксов)
        if CHECK_BRAND and brand_queue:
            nq = len(brand_queue)
            print(f"    🔍 OCR бренда (1 проход/фото, union боксов): {nq} позитивов...", flush=True)
            step = max(25, nq // 10)
            t_ocr = time.time()
            for k, (ri, scene, boxes) in enumerate(brand_queue, 1):
                status, det = check_brand_in_region(scene, boxes)
                brand_results[ri] = (status, det)
                if k % step == 0 or k == nq:
                    sp = (time.time() - t_ocr) / k * 1000
                    print(f"       OCR бренд: {k}/{nq}  ({sp:.0f}мс/фото)", flush=True)

        # ── Автосейв чекпоинта по батчам ──
        since_save += len(b_urls)
        if autosave_every and since_save >= autosave_every:
            _save_checkpoint(checkpoint_path, results, compat_results, input_hash,
                             os.path.basename(input_path), brand_results)
            print(f"    💾 Чекпоинт сохранён ({len(results)} результатов)", flush=True)
            since_save = 0

    # Финальный чекпоинт (на случай падения на записи Excel)
    if autosave_every:
        _save_checkpoint(checkpoint_path, results, compat_results, input_hash,
                         os.path.basename(input_path), brand_results)

    # Размножить дубликаты
    if dup_saved:
        replicated = {}; replicated_compat = {}; replicated_brand = {}
        first_to_group = {}
        for url, rows in url_map.items():
            first = rows[0]
            if first in results:
                for ri in rows:
                    replicated[ri] = results[first]
                    if first in compat_results:
                        replicated_compat[ri] = compat_results[first]
                    if first in brand_results:
                        replicated_brand[ri] = brand_results[first]
                first_to_group[first] = rows
        # Реплицируем эмбеддинги: дубликаты получают эмбеддинг первого в группе
        if positive_embeddings:
            for first, rows in first_to_group.items():
                if first in positive_embeddings:
                    for ri in rows:
                        positive_embeddings[ri] = positive_embeddings[first]
        # Восстанавливаем порядок
        if positive_order:
            new_order = []
            seen = set()
            for ri in positive_order:
                if ri in first_to_group:
                    for dup in first_to_group[ri]:
                        if dup not in seen:
                            new_order.append(dup)
                            seen.add(dup)
                elif ri not in seen:
                    new_order.append(ri)
                    seen.add(ri)
            positive_order = new_order
        results = replicated
        compat_results = replicated_compat
        brand_results = replicated_brand

    # ── CLIP-дедуп: присвоить image_id всем "ДА" ──
    image_ids = {}
    if image_id and positive_embeddings and positive_order:
        pos_order = [ri for ri in positive_order
                     if results.get(ri, ("",))[0] == "ДА"]
        if pos_order:
            image_ids = _clip_dedup_from_embeddings(
                positive_embeddings, pos_order, threshold=0.999, verbose=True)
            unique_groups = len(set(image_ids.values()))
            dup_count = len(pos_order) - unique_groups
            print(f"  🔬 Присвоено image_id: {len(image_ids)} позитивам "
                  f"({unique_groups} уникальных, {dup_count} дублей)")
        else:
            print(f"  🔬 Нет позитивов для CLIP-дедупа")
    elif image_id:
        print(f"  🔬 Нет позитивов для CLIP-дедупа")

    # Запись
    for ri in range(2, ws.max_row+1):
        if ri in results:
            s, conf, cls, bbox = results[ri]
            fill = GREEN if s == "ДА" else (YELLOW if s == "ERROR" else RED)
            ws.cell(row=ri,column=c_found).value = s
            ws.cell(row=ri,column=c_conf).value = conf
            ws.cell(row=ri,column=c_class).value = cls
            ws.cell(row=ri,column=c_bbox).value = bbox
            cols = [c_found,c_conf,c_class,c_bbox]
            if c_compat is not None:
                cp, kw = compat_results.get(ri, ("", ""))
                ws.cell(row=ri,column=c_compat).value = (f"{cp} ({kw})" if cp == "да" else cp)
                cols.append(c_compat)
            if c_brand_ocr is not None:
                bs, bdet = brand_results.get(ri, ("", ""))
                ws.cell(row=ri,column=c_brand_ocr).value = bs
                ws.cell(row=ri,column=c_brand_txt).value = bdet
                bfill = GREEN if bs == "ДА" else (GRAY if bs == "СЕРАЯ ЗОНА" else RED)
                ws.cell(row=ri,column=c_brand_ocr).fill = bfill
                ws.cell(row=ri,column=c_brand_txt).fill = bfill
            # MaxConf — наибольшая уверенность из всех боксов на фото
            if conf:
                mc = max(float(v.split(':')[1]) for v in conf.split(', ') if ':' in v)
            else:
                mc = 0.0 if s == "НЕТ" else None
            ws.cell(row=ri,column=c_maxconf).value = mc
            cols.append(c_maxconf)
            if c_image_id is not None:
                ws.cell(row=ri,column=c_image_id).value = image_ids.get(ri, "")
                cols.append(c_image_id)
            for c in cols: ws.cell(row=ri,column=c).fill = fill

    elapsed = time.time() - t0
    speed = elapsed / len(unique) * 1000 if unique else 0
    print(f"\n{'='*50}")
    print(f"  ГОТОВО за {elapsed:.0f}s ({speed:.0f}мс/изобр)")
    print(f"  Найдено: {found} | Ошибок: {errored} | Всего: {len(urls)}")
    print(f"{'='*50}")

    wb.save(output_path)
    print(f"  Сохранено: {output_path}\n")

    # Успешно завершили → чекпоинт больше не нужен
    if autosave_every and os.path.exists(checkpoint_path):
        try:
            os.remove(checkpoint_path)
            print(f"  🗑 Чекпоинт удалён (завершено успешно)")
        except Exception:
            pass
    return output_path


def checkpoint_to_excel(checkpoint_path, input_excel, output_path=None, image_col=2):
    """Самодостаточная конвертация pkl-чекпоинта → Excel (для Colab-ячейки и CLI)."""
    with open(checkpoint_path, 'rb') as f:
        data = pickle.load(f)
    results = data.get("results", {}) if isinstance(data, dict) else {}
    compat_results = data.get("compat_results", {}) if isinstance(data, dict) else {}
    brand_results = data.get("brand_results", {}) if isinstance(data, dict) else {}
    if not results:
        print("  ⚠️ В чекпоинте нет результатов")
        return None
    wb = load_workbook(input_excel); ws = wb.active
    c_found = ws.max_column + 1; c_conf = c_found + 1
    c_class = c_conf + 1; c_bbox = c_class + 1
    heads = [(c_found,"Лого"),(c_conf,"Confidence"),(c_class,"Класс"),(c_bbox,"BBox")]
    c_compat = None
    if compat_results:
        c_compat = c_bbox + 1
        heads.append((c_compat, "Совместимость"))
    c_brand_ocr = None; c_brand_txt = None
    if brand_results:
        c_brand_ocr = (c_compat if c_compat is not None else c_bbox) + 1
        c_brand_txt = c_brand_ocr + 1
        heads.append((c_brand_ocr, "OCR бренд"))
        heads.append((c_brand_txt, "OCR текст"))
    c_maxconf = (c_brand_txt if c_brand_txt is not None else
                 (c_compat if c_compat is not None else c_bbox)) + 1
    heads.append((c_maxconf, "MaxConf"))
    for c, n in heads:
        cell = ws.cell(row=1,column=c); cell.value = n; cell.fill = HEADER; cell.font = HF
    # Размножить по дублям URL
    url_map = {}
    for r in range(2, ws.max_row+1):
        v = ws.cell(row=r, column=image_col).value
        if v and str(v).startswith('http'):
            url_map.setdefault(str(v), []).append(r)
    for url, rows in url_map.items():
        first = rows[0]
        if first in results:
            for ri in rows:
                results.setdefault(ri, results[first])
                if first in compat_results:
                    compat_results.setdefault(ri, compat_results[first])
    written = 0
    for ri in range(2, ws.max_row+1):
        if ri in results:
            s, conf, cls, bbox = results[ri]
            fill = GREEN if s == "ДА" else (YELLOW if s == "ERROR" else RED)
            ws.cell(row=ri,column=c_found).value = s
            ws.cell(row=ri,column=c_conf).value = conf
            ws.cell(row=ri,column=c_class).value = cls
            ws.cell(row=ri,column=c_bbox).value = bbox
            cols = [c_found,c_conf,c_class,c_bbox]
            if c_compat is not None:
                cp, kw = compat_results.get(ri, ("", ""))
                ws.cell(row=ri,column=c_compat).value = (f"{cp} ({kw})" if cp == "да" else cp)
                cols.append(c_compat)
            if c_brand_ocr is not None:
                bs, bdet = brand_results.get(ri, ("", ""))
                ws.cell(row=ri,column=c_brand_ocr).value = bs
                ws.cell(row=ri,column=c_brand_txt).value = bdet
                bfill = GREEN if bs == "ДА" else (GRAY if bs == "СЕРАЯ ЗОНА" else RED)
                ws.cell(row=ri,column=c_brand_ocr).fill = bfill
                ws.cell(row=ri,column=c_brand_txt).fill = bfill
            if conf:
                mc = max(float(v.split(':')[1]) for v in conf.split(', ') if ':' in v)
            else:
                mc = 0.0 if s == "НЕТ" else None
            ws.cell(row=ri,column=c_maxconf).value = mc
            cols.append(c_maxconf)
            for c in cols: ws.cell(row=ri,column=c).fill = fill
            written += 1
    if output_path is None:
        output_path = os.path.splitext(checkpoint_path)[0].replace('.checkpoint','') + '_partial.xlsx'
    wb.save(output_path)
    print(f"  ✅ Конвертировано {written} строк → {output_path}")
    return output_path


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='YOLO Logo Detector')
    p.add_argument('excel', help='Excel-файл с URL')
    p.add_argument('--model', '-m', required=True, help='Путь к .pt модели')
    p.add_argument('--output', '-o', default=None, help='Выходной Excel')
    p.add_argument('--max', '-n', type=int, default=None, help='Максимум изображений')
    p.add_argument('--conf', type=float, default=0.25, help='Порог confidence')
    p.add_argument('--col', type=int, default=2, help='Колонка с URL')
    p.add_argument('--workers', '-w', type=int, default=6, help='Потоки загрузки')
    p.add_argument('--batch', type=int, default=1000, help='Размер пакета')
    p.add_argument('--imgsz', type=int, default=960, help='Размер изображения (выше = видит мельче)')
    p.add_argument('--check-compat', action='store_true',
                   help='OCR-проверка слов совместимости на позитивах (+колонка)')
    p.add_argument('--check-brand', action='store_true',
                   help='OCR-проверка бренда внутри YOLO-боксов')
    p.add_argument('--brand-config', default=None,
                   help='Путь к project.json с настройками OCR-бренда (по умолч. рядом с моделью)')
    p.add_argument('--brand', default=None,
                   help='Список брендов через запятую (перекрывает brand из project.json)')
    p.add_argument('--exclude', default=None,
                   help='Текст, отклоняющий находку, через запятую (напр. совместим)')
    p.add_argument('--normalize-ocr', action='store_true',
                   help='Вычищать не-буквенно-цифровые символы из текста (br:and → BRAND)')
    p.add_argument('--box-pad', type=float, default=None,
                   help='Расширение YOLO-бокса для OCR (доля, default 0.15)')
    p.add_argument('--autosave-every', type=int, default=0,
                   help='Автосейв чекпоинта каждые N фото (0=выкл)')
    p.add_argument('--resume', action='store_true', help='Продолжить с чекпоинта')
    p.add_argument('--checkpoint', default=None, help='Путь к pkl-чекпоинту')
    p.add_argument('--no-image-id', action='store_true',
                   help='Отключить CLIP-дедуп (по умолчанию включён)')
    a = p.parse_args()

    CONF_THRESHOLD = a.conf; IMAGE_COL = a.col
    MAX_WORKERS = a.workers; BATCH_SIZE = a.batch; IMGSZ = a.imgsz
    CHECK_COMPAT = a.check_compat
    if CHECK_COMPAT:
        load_compat_config()
    CHECK_BRAND = a.check_brand
    if CHECK_BRAND:
        load_brand_config(model_path=a.model, config_path=a.brand_config)
        if a.brand is not None:
            BRAND_TEXTS = [b.strip().upper() for b in a.brand.split(',') if b.strip()]
        if a.box_pad is not None:
            BOX_PAD = a.box_pad
        if a.exclude is not None:
            EXCLUDE_TEXTS = [x.strip().upper() for x in a.exclude.split(',') if x.strip()]
        if a.normalize_ocr:
            NORMALIZE_OCR = True
    process_excel(a.excel, a.model, a.output, a.max,
                  autosave_every=a.autosave_every, resume=a.resume,
                  checkpoint_path=a.checkpoint,
                  image_id=not a.no_image_id)
