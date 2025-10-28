#!/usr/bin/env python3
import os, re, time, json, csv, argparse, hashlib
from urllib.parse import urlencode, urljoin, urlsplit, parse_qsl
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm
from tenacity import retry, stop_after_attempt, wait_fixed
from PIL import Image
from io import BytesIO

# --- Selenium imports for optional robust pagination ---
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.common.keys import Keys

BASE = "https://avarchives.icrc.org"
ADVANCED = f"{BASE}/Search/AdvancedSearch"
REBOUND = f"{BASE}/Search/ReboundSearch"
DETAIL_RE = re.compile(r"^/Picture/\d+$")
# Known image host / pattern (see detail pages)
MEDIA_PREFIX = "https://media.avarchives.icrc.org/imagepublic/"
# Sizes typically available on record pages: "Original size", "Size 1920", "Size 500"
DEFAULT_SIZE = 1920  # fallback to 500 if 1920 not available
MEDIA_RE = re.compile(r"https?://media\.avarchives\.icrc\.org/.+?\.JPG$", re.I)

# -------- Robust labeled-field parsing (works on plain text of the page) --------
LABELS = [
    "Reference", "Date", "Country/Region", "Caption", "Photographer",
    "Keyword", "Person appearing", "Confidentiality level",
    "Publication restrictions", "Copyright", "Description",
    "Original material", "Resolution", "Orientation", "Colour/B&W"
]

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()

def extract_fields_from_text(page_text: str) -> dict:
    """Parse fields by scanning the visible text and slicing each label's block
    from '<Label> :' up to the next label. Returns dict[label] = value.
    """
    text = page_text.replace("\r", "")
    out = {}
    # Find positions of each label
    positions = []
    for lab in LABELS:
        m = re.search(rf"(^|\n)\s*{re.escape(lab)}\s*:\s*", text, flags=re.IGNORECASE)
        if m:
            positions.append((m.start(), lab))
    positions.sort()
    # Add sentinel end
    positions.append((len(text), "__END__"))
    for i in range(len(positions)-1):
        start, lab = positions[i]
        end, _ = positions[i+1]
        block = text[start:end]
        # Remove the label prefix up to first colon
        block = re.sub(rf"^.*?{re.escape(lab)}\s*:\s*", "", block, flags=re.IGNORECASE|re.DOTALL)
        val = _norm(block)
        out[lab] = val
    return out

HEADERS = {
    "User-Agent": "ICRC-Research-Scraper (respectful; contact: your-email@example.org)",
    "Cache-Control": "no-cache",
    "Pragma": "no-cache",
}

# --------------- Selenium helpers ---------------
def init_driver(headless: bool = True, user_agent: str | None = None, profile_dir: str | None = None, debug_port: int | None = None):
    opts = Options()
    if headless:
        opts.add_argument("--headless=new")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    if user_agent:
        opts.add_argument(f"--user-agent={user_agent}")
    # Reduce caching effects
    opts.add_argument("--disable-cache")
    opts.add_argument("--disable-application-cache")
    # Per-worker isolation and stability
    if profile_dir:
        os.makedirs(profile_dir, exist_ok=True)
        opts.add_argument(f"--user-data-dir={os.path.abspath(profile_dir)}")
    if debug_port:
        opts.add_argument(f"--remote-debugging-port={debug_port}")
    driver = webdriver.Chrome(options=opts)
    driver.set_page_load_timeout(60)
    return driver

def build_seed_url(start_page: int) -> str:
    # Use the site's numeric params that appear in real pager URLs
    params = {
        "DisplayPicture.CollectionType": "3",   # Picture
        "DisplayPicture.CurrentPage": str(start_page),
        "DisplayPicture.DisplayOption": "0",    # Mosaic
        "DisplayPicture.ResultPerPage": "30",
        "DisplayPicture.SortOption": "4",       # DateDesc
        "DisplaySound.CollectionType": "Sound",
        "DisplaySound.CurrentPage": "1",
        "DisplaySound.DisplayOption": "Vignet",
        "DisplaySound.ResultPerPage": "30",
        "DisplaySound.SortOption": "DateDesc",
        "DisplayFilm.CollectionType": "Film",
        "DisplayFilm.CurrentPage": "1",
        "DisplayFilm.DisplayOption": "Vignet",
        "DisplayFilm.ResultPerPage": "30",
        "DisplayFilm.SortOption": "DateDesc",
        "RefreshTarget": "3",                    # Picture pane
        "MediaType": "0",                       # AllMedia tab
        "nocache": str(int(time.time()))
    }
    return f"{ADVANCED}?{urlencode(params)}"

def selenium_get_picture_links(driver) -> list[str]:
    # Wait for any picture links to be present
    WebDriverWait(driver, 30).until(
        EC.presence_of_element_located((By.CSS_SELECTOR, "a[href^='/Picture/']"))
    )
    soup = BeautifulSoup(driver.page_source, "lxml")
    return sorted({a['href'] for a in soup.select("a[href^='/Picture/']")})



# --- Selenium: detect grid changes between pages ---

def get_first_picture_id_from_dom(driver):
    els = driver.find_elements(By.CSS_SELECTOR, "a[href^='/Picture/']")
    for el in els:
        href = el.get_attribute("href") or ""
        if "/Picture/" in href:
            return href.rsplit("/", 1)[-1]
    return None


def wait_for_picture_grid_change(driver, prev_first_id, timeout=25):
    WebDriverWait(driver, timeout).until(
        lambda d: (fid := get_first_picture_id_from_dom(d)) is not None and fid != prev_first_id
    )


# --- Ensure the Photo tab is active so the pager/input exist ---

def ensure_photo_tab_active(driver, timeout=20):
    """Click the 'Photo' tab if needed, then wait for picture links to appear."""
    try:
        # If we already see picture tiles, assume photo tab is active
        els = driver.find_elements(By.CSS_SELECTOR, "a[href^='/Picture/']")
        if els:
            return
        # Try clicking a link that looks like the Photo tab
        # Prefer explicit 'Photo' text; fallback to any anchor that toggles picture pane
        try:
            tab = WebDriverWait(driver, 5).until(
                EC.element_to_be_clickable((By.XPATH, "//a[normalize-space()='Photo' or contains(., 'Photo')]"))
            )
            driver.execute_script("arguments[0].click();", tab)
        except Exception:
            # Fallback: any anchor that references DisplayPicture.CollectionType
            try:
                tab = WebDriverWait(driver, 5).until(
                    EC.element_to_be_clickable((By.XPATH, "//a[contains(@href,'DisplayPicture.CollectionType')]"))
                )
                driver.execute_script("arguments[0].click();", tab)
            except Exception:
                pass
        WebDriverWait(driver, timeout).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, "a[href^='/Picture/']"))
        )
    except Exception:
        pass


# --- Selenium: jump-to-page via pager input ---

def find_pager_input(driver):
    """Try multiple strategies to locate the pager input box."""
    css_candidates = [
        "input[name*='CurrentPage']",
        "input[id*='CurrentPage']",
        "input[name*='DisplayPicture.CurrentPage']",
        "input[id*='DisplayPicture.CurrentPage']",
        "nav input[type='number']", "form input[type='number']",
        "nav input[type='text']",   "form input[type='text']",
    ]
    for sel in css_candidates:
        els = driver.find_elements(By.CSS_SELECTOR, sel)
        for el in els:
            try:
                if el.is_displayed() and el.is_enabled():
                    return el
            except Exception:
                continue
    # As a fallback, look for an input near a label containing 'Page'
    for xp in [
        "//*[contains(normalize-space(.), 'Page')]/following::input[1]",
        "//label[contains(normalize-space(.), 'Page')]/following::input[1]",
        "//*[contains(normalize-space(.), 'of')]/preceding::input[1]",
    ]:
        try:
            el = driver.find_element(By.XPATH, xp)
            if el.is_displayed() and el.is_enabled():
                return el
        except Exception:
            continue
    return None


def find_pager_submit(driver):
    """Best-effort: find a 'Go'/'>' submit control near the pager input."""
    xpaths = [
        "//button[contains(., 'Go') or normalize-space(text())='>']",
        "//input[@type='submit' or @type='button'][contains(@value,'Go') or @value='>']",
    ]
    for xp in xpaths:
        try:
            btn = driver.find_element(By.XPATH, xp)
            if btn.is_displayed() and btn.is_enabled():
                return btn
        except Exception:
            continue
    return None


def selenium_jump_to_page(driver, target_page: int, timeout: int = 30) -> bool:
    """Enter a page number in the pager input and submit. Returns True iff we end up on that page."""
    ensure_photo_tab_active(driver)

    # Wait for some picture links to exist so the pager strip is present
    WebDriverWait(driver, 30).until(
        EC.presence_of_element_located((By.CSS_SELECTOR, "a[href^='/Picture/']"))
    )

    inp = find_pager_input(driver)
    if not inp:
        return False

    # Scroll into view (pager may be off-screen)
    try:
        driver.execute_script("arguments[0].scrollIntoView({block:'center'});", inp)
        time.sleep(0.2)
    except Exception:
        pass

    # Clear existing value robustly (handle number inputs and various OSes)
    try:
        inp.click()
        inp.clear()
    except Exception:
        try:
            inp.click(); inp.send_keys(Keys.CONTROL, 'a'); inp.send_keys(Keys.BACKSPACE)
        except Exception:
            try:
                inp.click(); inp.send_keys(Keys.COMMAND, 'a'); inp.send_keys(Keys.BACKSPACE)
            except Exception:
                pass

    inp.send_keys(str(target_page))

    # Try Enter, then nearby submit, then JS form submit
    before_id = get_first_picture_id_from_dom(driver)
    inp.send_keys(Keys.ENTER)

    def on_target(d):
        cp = get_current_page_number(d)
        return (cp == target_page)

    def input_value_is_target(d):
        try:
            el = find_pager_input(d)
            if not el:
                return False
            v = (el.get_attribute("value") or "").strip()
            return v.isdigit() and int(v) == target_page
        except Exception:
            return False

    try:
        WebDriverWait(driver, timeout).until(lambda d: on_target(d) or input_value_is_target(d))
        # If only input matched but label didn't, re-check get_current_page_number
        cp = get_current_page_number(driver)
        return (cp == target_page)
    except Exception:
        # Retry once: retype and press Enter again
        try:
            inp.click(); inp.clear(); inp.send_keys(str(target_page)); inp.send_keys(Keys.ENTER)
            WebDriverWait(driver, timeout).until(lambda d: on_target(d) or input_value_is_target(d))
            cp = get_current_page_number(driver)
            return (cp == target_page)
        except Exception:
            pass
        # Try clicking a nearby submit/pager button
        btn = find_pager_submit(driver)
        if btn:
            try:
                driver.execute_script("arguments[0].click();", btn)
                WebDriverWait(driver, timeout).until(lambda d: on_target(d) or input_value_is_target(d))
                cp = get_current_page_number(driver)
                return (cp == target_page)
            except Exception:
                pass
        # Last resort: submit the nearest form via JS
        try:
            driver.execute_script("var f=arguments[0].closest('form'); if(f){ f.submit(); }", inp)
            WebDriverWait(driver, timeout).until(lambda d: on_target(d) or input_value_is_target(d))
            cp = get_current_page_number(driver)
            return (cp == target_page)
        except Exception:
            pass

    # If we get here, as a final hint try waiting for grid change (in case label is missing) and recheck once
    try:
        wait_for_picture_grid_change(driver, before_id, timeout=timeout)
        return get_current_page_number(driver) == target_page
    except Exception:
        return False

PAGE_LABEL_RE = re.compile(r"Page\s+(\d+)\s+of\s+(\d+)")

def get_current_page_number(driver) -> int | None:
    """Try to parse the current page number from the pager input; fallback to text/links."""
    # 1) Prefer the pager input's current value
    try:
        inp = find_pager_input(driver)
        if inp:
            val = (inp.get_attribute("value") or "").strip()
            if val.isdigit():
                return int(val)
    except Exception:
        pass
    # 2) Fallback: parse the 'Page N of M' label (may miss N because it is an <input>)
    html = driver.page_source
    m = PAGE_LABEL_RE.search(html)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            pass
    # 3) Fallback: infer from available pager anchors
    soup = BeautifulSoup(html, "lxml")
    nums = []
    for a in soup.select("a[href*='DisplayPicture.CurrentPage=']"):
        m2 = re.search(r"DisplayPicture\.CurrentPage=(\d+)", a.get("href", ""))
        if m2:
            nums.append(int(m2.group(1)))
    return max(nums) if nums else None



def ensure_at_start_page(driver, start_page: int, max_attempts: int = 4):
    """Prefer entering the page number into the pager input; if that fails,
    force-load the exact URL a few times with a cache-buster and verify."""
    # Try the in-page pager first
    try:
        if selenium_jump_to_page(driver, start_page, timeout=25):
            return
    except Exception:
        pass
    # Direct navigation fallback with cache-buster and strict verification
    for attempt in range(1, max_attempts + 1):
        url = build_seed_url(start_page) + f"&cb={int(time.time()*1000)}_{attempt}"
        driver.get(url)
        WebDriverWait(driver, 25).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, "a[href^='/Picture/']"))
        )
        ensure_photo_tab_active(driver)
        cur = get_current_page_number(driver)
        if cur == start_page:
            return
        time.sleep(0.6)
    raise RuntimeError(f"Could not confirm page {start_page}; last seen page {cur}")

def extract_media_links(soup: BeautifulSoup):
    """Return sorted list of direct JPEG URLs found on the detail page."""
    urls = set()
    # Prefer explicit <a href="...imagepublic/...JPG">
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if MEDIA_RE.search(href):
            urls.add(href)
    # Fallback: sometimes the main <img src> carries the URL
    for img in soup.find_all("img", src=True):
        src = img["src"].strip()
        if MEDIA_RE.search(src):
            if src.startswith("http"):
                urls.add(src)
            else:
                urls.add(urljoin(BASE, src))
    return sorted(urls)


def choose_preferred_size(urls, preferred=1920):
    """Pick the best available image URL.
    Priority:
      1) Original (no _#### suffix)
      2) Exact preferred size (e.g., _1920)
      3) Largest numeric size available
    """
    if not urls:
        return None

    # Normalize casing for checks
    def tail(u):
        return os.path.basename(u)

    def is_original(u):
        # No size suffix like _1920.JPG or _500.JPG
        return not re.search(r"_(\d{3,4})\.JPG$", tail(u).upper())

    # 1) Prefer original (full) if present
    originals = [u for u in urls if is_original(u)]
    if originals:
        return originals[0]

    # 2) Exact preferred match
    up = [u.upper() for u in urls]
    for i, u in enumerate(up):
        if f"_{preferred}.JPG" in u:
            return urls[i]

    # 3) Otherwise pick the largest numeric suffix
    def size_of(u):
        m = re.search(r"_([0-9]{3,4})\.JPG$", tail(u).upper())
        return int(m.group(1)) if m else 0
    return sorted(urls, key=size_of, reverse=True)[0]


# --- Probe constructed URLs for higher-res images if not exposed on page ---
def probe_constructed_urls(session, detail_url, reference, prefer_sizes=(None, 1920, 1500, 1200, 1000, 800, 500)):
    """If high-res isn't exposed on the page, try constructed URLs using the reference.
    Priority: original (no suffix) → 1920 → 1500 → 1200 → 1000 → 800 → 500.
    Returns: (best_url, content_bytes, label) where label is 'original' or the numeric size.
    """
    if not reference:
        return (None, None, None)
    base = f"https://media.avarchives.icrc.org/imagepublic/{reference}"
    hdrs = {
        "User-Agent": HEADERS["User-Agent"],
        "Referer": detail_url,
        "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    }
    for sz in prefer_sizes:
        url = f"{base}.JPG" if sz is None else f"{base}_{sz}.JPG"
        try:
            r = session.get(url, headers=hdrs, timeout=30)
            if r.ok and r.content:
                return (url, r.content, "original" if sz is None else str(sz))
        except requests.RequestException:
            pass
        time.sleep(0.2)
    return (None, None, None)


# --- Helper to get image size from bytes ---
def image_size_from_bytes(b: bytes):
    try:
        im = Image.open(BytesIO(b))
        return im.size  # (width, height)
    except Exception:
        return (None, None)

def build_search_url(page:int) -> str:
    params = {
        "DisplayPicture.CollectionType": "Picture",
        "DisplayPicture.CurrentPage": str(page),
        "DisplayPicture.DisplayOption": "Mosaic",
        "DisplayPicture.ResultPerPage": "30",
        "DisplayPicture.SortOption": "DateDesc",
        # Hints; server will overwrite with accurate values
        "DisplayPicture.CountPage": "1",
        "DisplayPicture.ResultCount": "0",
        # Keep Film/Sound panes present
        "DisplayFilm.CollectionType": "Film",
        "DisplayFilm.CurrentPage": "1",
        "DisplayFilm.DisplayOption": "Vignet",
        "DisplayFilm.ResultPerPage": "30",
        "DisplayFilm.SortOption": "DateDesc",
        "DisplaySound.CollectionType": "Sound",
        "DisplaySound.CurrentPage": "1",
        "DisplaySound.DisplayOption": "Vignet",
        "DisplaySound.ResultPerPage": "30",
        "DisplaySound.SortOption": "DateDesc",
        # Ask server to refresh the Picture pane; it will set the right code
        "RefreshTarget": "AllMedia",
        # 0 = All media tab (server will keep whatever is canonical)
        "MediaType": "0",
    }
    return f"{ADVANCED}?{urlencode(params)}"


# --- Pagination helpers using server-provided query string ---
def get_pagination_baseline(session: requests.Session, start_page: int) -> dict:
    """Fetch the requested start page once to capture query params, then
    normalize to the numeric codes the site uses when paging via GET.
    We'll mutate only DisplayPicture.CurrentPage on each iteration.
    """
    seed_url = build_search_url(start_page)
    r = get(seed_url, session)
    parts = urlsplit(r.url)
    params = dict(parse_qsl(parts.query))

    # --- Normalize to numeric codes the site expects when paging ---
    # Picture tab
    params["DisplayPicture.CollectionType"] = "3"   # 3 == Picture
    params["DisplayPicture.DisplayOption"]   = "0"   # 0 == Mosaic
    params["DisplayPicture.SortOption"]      = "4"   # 4 == DateDesc
    params["DisplayPicture.ResultPerPage"]   = params.get("DisplayPicture.ResultPerPage", "30")
    # Refresh target must be the Picture pane for page switching
    params["RefreshTarget"] = "3"                     # 3 == Picture pane
    # Top-level media tab: 0 == All media (works; server keeps canonical)
    params["MediaType"] = "0"

    # Force current page to our start page
    params["DisplayPicture.CurrentPage"] = str(start_page)
    return params
def build_advanced_page_url(base_params: dict, page: int) -> str:
    p = dict(base_params)
    p["DisplayPicture.CurrentPage"] = str(page)
    return f"{ADVANCED}?{urlencode(p)}"

import copy

def build_rebound_url(base_params: dict, page: int) -> str:
    p = copy.deepcopy(base_params)
    p["DisplayPicture.CurrentPage"] = str(page)
    return f"{REBOUND}?{urlencode(p)}"

@retry(stop=stop_after_attempt(4), wait=wait_fixed(2))
def get(url, session:requests.Session):
    r = session.get(url, headers=HEADERS, timeout=20)
    r.raise_for_status()
    return r

def parse_result_page(html:str):
    """
    Return list of hrefs like /Picture/108613 from a results page.
    """
    soup = BeautifulSoup(html, "lxml")
    links = []
    # Each mosaic tile typically has a "Full record" link pointing to /Picture/<id>
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if DETAIL_RE.match(href):
            links.append(href)
    # De-dup in case of repeats
    return sorted(set(links))

# --- Pager link extraction for robust pagination ---
PAGER_RE = re.compile(r"DisplayPicture\.CurrentPage=(\d+)")

def find_next_page_url(html: str, current_page: int) -> str | None:
    """Find the pager's explicit link to the next page by scanning all anchors.
    Prefer the anchor whose query has DisplayPicture.CurrentPage == current_page+1.
    Returns absolute URL or None if not found.
    """
    soup = BeautifulSoup(html, "lxml")
    candidates = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        m = PAGER_RE.search(href)
        if m:
            try:
                page_num = int(m.group(1))
            except Exception:
                continue
            candidates.append((page_num, href))
    if not candidates:
        return None
    # Prefer the exact next page; otherwise the smallest page > current
    target = current_page + 1
    best = None
    for page_num, href in candidates:
        if page_num == target:
            best = href; break
        if page_num > current_page:
            if best is None or page_num < best[0]:
                best = (page_num, href)
    if best is None:
        return None
    href = best if isinstance(best, str) else best[1]
    return urljoin(BASE, href)

# --- Selenium: go to explicit Next-page URL derived from the DOM ---
def selenium_goto_next_page(driver, current_page: int, timeout: int = 30) -> bool:
    """Navigate to the next page using the explicit href in the pager (DisplayPicture.CurrentPage=current_page+1)."""
    html = driver.page_source
    target = current_page + 1
    next_url = find_next_page_url(html, current_page)
    # Debug log for next navigation
    try:
        print(f"[debug] next_url for page {current_page} -> {next_url}")
    except Exception:
        pass
    if not next_url:
        return False
    prev_first = get_first_picture_id_from_dom(driver)
    # Navigate and wait for grid change
    driver.get(next_url)
    try:
        wait_for_picture_grid_change(driver, prev_first, timeout=timeout)
    except Exception:
        # Even if we didn't detect a first-tile change, continue to verify via pager value
        pass
    # Verify we actually landed on target page; if not, return False so caller can fallback
    cur = get_current_page_number(driver)
    if cur != target:
        # Debug: try once more by hard GET to canonical target URL
        driver.get(build_seed_url(target))
        try:
            wait_for_picture_grid_change(driver, prev_first, timeout=timeout)
        except Exception:
            pass
        cur = get_current_page_number(driver)
    return cur == target

def text_after_label(soup, label_text):
    """
    Find 'Label :  value' lines on the detail page
    """
    # In this site’s HTML, labels like "Reference :" and "Caption :" appear as text nodes near their values
    # We'll scan for strings matching the label and read the following text or sibling.
    el = soup.find(string=re.compile(rf"^\s*{re.escape(label_text)}\s*:", re.I))
    if not el:
        return None
    # value may be in the next sibling or next elements
    # We'll join the next siblings until newline or another label
    value_parts = []
    for sib in el.parent.find_all_next(text=True, limit=10):
        s = sib.strip()
        if not s:
            continue
        # stop if next label encountered
        if re.match(r".+ :$", s):
            break
        # Avoid repeating the label itself
        if s.lower().startswith(label_text.lower()):
            continue
        value_parts.append(s)
        # Heuristic: break after first non-empty text that isn't a label
        if len(value_parts) >= 1:
            break
    return " ".join(value_parts).strip() or None

def parse_keywords(soup):
    # Try via labeled text first
    k = text_after_label(soup, "Keyword")
    if not k:
        return []
    items = re.split(r"[;\n]", k)
    return [s.strip(" ;") for s in items if s.strip(" ;")]

def parse_reference(soup):
    ref = text_after_label(soup, "Reference")
    if ref:
        # Reference often already trimmed, e.g., V-P-BW-E-00015
        return ref.split()[0]
    # Sometimes the file path is on the large preview <img src="">
    img = soup.find("img", src=True)
    if img and "imagepublic" in img["src"]:
        m = re.search(r"/imagepublic/([^_]+)_\d+\.JPG", img["src"], re.I)
        if m:
            return m.group(1)
    return None

def derive_image_urls(reference:str, preferred_size:int):
    # Try 1920, then 500; you can also probe original (no suffix) if allowed
    candidates = [f"{reference}_{preferred_size}.JPG", f"{reference}_500.JPG"]
    return [MEDIA_PREFIX + c for c in candidates]

def build_caption(row):
    """Build short, factual training caption."""
    parts = ["icrcstyle"]
    if row.get("caption"):
        parts.append(row["caption"])
    if row.get("country_region"):
        parts.append(row["country_region"])
    if row.get("date"):
        parts.append(row["date"])
    # Add first sentence of description (short) if present
    desc = row.get("description")
    if desc:
        parts.append(desc.split(".")[0][:140])
    parts.append("documentary realism, natural light, 35mm, muted colors")
    return ", ".join([p for p in parts if p])

def scrape_detail(session, href, out_img_dir, size_px, only_unrestricted=True, sleep_sec=1.0):
    url = urljoin(BASE, href)
    r = get(url, session)
    soup = BeautifulSoup(r.text, "lxml")

    # Parse a text snapshot for robust field extraction
    page_text = soup.get_text("\n")
    fields = extract_fields_from_text(page_text)

    reference = fields.get("Reference") or parse_reference(soup)
    caption = fields.get("Caption") or text_after_label(soup, "Caption")
    date = fields.get("Date") or text_after_label(soup, "Date")
    country = fields.get("Country/Region") or text_after_label(soup, "Country/Region")
    photographer = fields.get("Photographer") or text_after_label(soup, "Photographer")
    confidentiality = fields.get("Confidentiality level") or text_after_label(soup, "Confidentiality level")
    publication = fields.get("Publication restrictions") or text_after_label(soup, "Publication restrictions")
    copyright_ = fields.get("Copyright") or text_after_label(soup, "Copyright")
    resolution = fields.get("Resolution") or text_after_label(soup, "Resolution")
    orientation = fields.get("Orientation") or text_after_label(soup, "Orientation")
    colorbw = fields.get("Colour/B&W") or text_after_label(soup, "Colour/B&W")
    description = fields.get("Description") or text_after_label(soup, "Description")

    # Normalize reference (first token)
    if reference:
        reference = reference.split()[0]

    # Keywords: prefer field text, else parse via helper
    keywords_text = fields.get("Keyword") or text_after_label(soup, "Keyword")
    if keywords_text:
        keywords = [s.strip(" ;") for s in re.split(r"[;\n]", keywords_text) if s.strip(" ;")]
    else:
        keywords = parse_keywords(soup)

    # Respect publication restrictions (keep public/no restrictions by default)
    if only_unrestricted:
        if not publication or "publication without restrictions" not in publication.lower():
            return None  # skip

    # ------- media URLs from page -------
    media_urls = extract_media_links(soup)
    chosen = choose_preferred_size(media_urls, preferred=size_px)

    img_path = None
    image_url_final = None
    actual_w = None
    actual_h = None
    size_label = None  # 'original' or numeric suffix as string

    dl_headers = {
        "User-Agent": HEADERS["User-Agent"],
        "Referer": url,
        "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    }

    content = None
    # Try the link exposed on the page first
    if chosen:
        try:
            resp = session.get(chosen, headers=dl_headers, timeout=30)
            if resp.ok and resp.content:
                content = resp.content
                image_url_final = chosen
                m = re.search(r"_([0-9]{3,4})\.JPG$", chosen.upper())
                size_label = m.group(1) if m else "original"
        except requests.RequestException:
            content = None

    # If we have nothing, or only a 500px, probe constructed URLs from the reference
    if (content is None) or (size_label == "500"):
        pc_url, pc_bytes, pc_label = probe_constructed_urls(session, url, reference, prefer_sizes=(None, 1920, 1500, 1200, 1000, 800, 500))
        if pc_bytes:
            content = pc_bytes
            image_url_final = pc_url
            size_label = pc_label

    # Save if we have bytes; record actual dimensions
    if content:
        actual_w, actual_h = image_size_from_bytes(content)
        tail = os.path.basename(image_url_final) if image_url_final else (reference or "icrc_image")
        base = (reference if reference else os.path.splitext(tail)[0])
        width_tag = f"_{actual_w}w" if actual_w else ""
        img_fn = f"{base}{width_tag}.jpg"
        img_path = os.path.join(out_img_dir, img_fn)
        with open(img_path, "wb") as f:
            f.write(content)

    time.sleep(sleep_sec)

    record = {
        "detail_url": url,
        "reference": reference,
        "caption": caption,
        "date": date,
        "country_region": country,
        "photographer": photographer,
        "confidentiality_level": confidentiality,
        "publication_restrictions": publication,
        "copyright": copyright_,
        "resolution": resolution,
        "orientation": orientation,
        "color_bw": colorbw,
        "keywords": keywords,
        "description": description,
        "image_url": image_url_final,
        "download_size_label": size_label,
        "actual_width": actual_w,
        "actual_height": actual_h,
        "image_path": img_path,
        "caption_for_training": build_caption({
            "caption": caption, "country_region": country, "date": date, "description": description
        })
    }
    return record

def save_jsonl(path, rows):
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            if r:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

def save_csv(path, rows, fieldnames):
    write_header = not os.path.exists(path)
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        for r in rows:
            if r:
                w.writerow({k: (r.get(k) if not isinstance(r.get(k), list) else ";".join(r.get(k))) for k in fieldnames})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start_page", type=int, default=1, help="Start page (DisplayPicture.CurrentPage)")
    ap.add_argument("--end_page", type=int, default=10, help="End page inclusive")
    ap.add_argument("--out_dir", type=str, default="./icrc_scrape")
    ap.add_argument("--size_px", type=int, default=DEFAULT_SIZE)
    ap.add_argument("--sleep", type=float, default=1.0, help="Seconds between requests")
    ap.add_argument("--keep_restricted", action="store_true", help="Include non-publication-without-restrictions records")
    ap.add_argument("--single_id", type=str, default=None, help="Scrape a single Picture by numeric ID or full URL")
    ap.add_argument("--selenium", action="store_true", help="Use Selenium for pagination (recommended)")
    ap.add_argument("--no_headless", action="store_true", help="Run Chrome with a visible window")
    ap.add_argument("--chrome_profile_dir", default=None, help="Unique Chrome user-data-dir for this worker")
    ap.add_argument("--remote_debug_port", type=int, default=None, help="Unique remote debugging port for this worker")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    out_img_dir = os.path.join(args.out_dir, "images")
    os.makedirs(out_img_dir, exist_ok=True)
    jsonl_path = os.path.join(args.out_dir, "icrc_photos.jsonl")
    csv_path = os.path.join(args.out_dir, "icrc_photos.csv")

    session = requests.Session()
    fieldnames = [
        "detail_url","reference","caption","date","country_region","photographer","confidentiality_level",
        "publication_restrictions","copyright",
        "resolution","orientation","color_bw","keywords","description",
        "image_url","download_size_label","actual_width","actual_height","image_path",
        "caption_for_training"
    ]

    if args.single_id:
        href = args.single_id if args.single_id.startswith("http") else f"/Picture/{args.single_id}"
        rec = scrape_detail(
            session, href, out_img_dir, args.size_px,
            only_unrestricted=(not args.keep_restricted),
            sleep_sec=args.sleep
        )
        if rec:
            save_jsonl(jsonl_path, [rec])
            save_csv(csv_path, [rec], fieldnames)
        return

    if args.selenium:
        driver = init_driver(
            headless=(not args.no_headless),
            user_agent=HEADERS.get("User-Agent"),
            profile_dir=args.chrome_profile_dir,
            debug_port=args.remote_debug_port,
        )
        try:
            current_page = args.start_page
            seen_refs = set()  # cross-page de-dup

            # Seed navigation so the pager exists before we try to use it
            seed_url = build_seed_url(current_page)
            driver.get(seed_url)
            WebDriverWait(driver, 25).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, "a[href^='/Picture/']"))
            )

            while current_page <= args.end_page:
                # Always start by ensuring we are on the *target* page.
                # If we just loaded the site or came from a previous page, use the pager input.
                try:
                    # Ensure grid exists (first load) so the pager is present
                    WebDriverWait(driver, 20).until(
                        EC.presence_of_element_located((By.CSS_SELECTOR, "a[href^='/Picture/']"))
                    )
                except Exception:
                    pass

                # Ensure Photo tab is active and the pager exists
                ensure_photo_tab_active(driver)

                # Always jump directly by typing into the pager for the target page
                ok = False
                try:
                    ok = selenium_jump_to_page(driver, current_page, timeout=30)
                except Exception:
                    ok = False
                if not ok:
                    try:
                        # Fallback: force-load the exact URL and verify
                        ensure_at_start_page(driver, current_page)
                        ok = True
                    except Exception as e:
                        print(f"[warn] could not jump or direct-nav to page {current_page}: {e}")
                        ok = False

                cur_dbg = get_current_page_number(driver)
                print(f"[info] confirmed current page: {cur_dbg} (target {current_page})")
                if cur_dbg != current_page:
                    # If we still failed to reach the target page, skip scraping to avoid duplicates
                    current_page += 1
                    continue

                try:
                    links = selenium_get_picture_links(driver)
                except Exception as e:
                    print(f"[warn] failed to read page {current_page}: {e}")
                    # hard reload the same target page
                    driver.get(build_seed_url(current_page))
                    time.sleep(1.0)
                    WebDriverWait(driver, 20).until(
                        EC.presence_of_element_located((By.CSS_SELECTOR, "a[href^='/Picture/']"))
                    )
                    try:
                        ensure_at_start_page(driver, current_page)
                    except Exception:
                        pass
                    links = selenium_get_picture_links(driver)

                if not links:
                    print(f"[info] no detail links found on page {current_page}")
                else:
                    page_rows = []
                    for href in tqdm(links, desc=f"Page {current_page}", unit="rec"):
                        try:
                            rec = scrape_detail(
                                session, href, out_img_dir, args.size_px,
                                only_unrestricted=(not args.keep_restricted),
                                sleep_sec=args.sleep
                            )
                            if rec:
                                ref = rec.get("reference")
                                if ref and ref in seen_refs:
                                    continue
                                if ref:
                                    seen_refs.add(ref)
                                page_rows.append(rec)
                        except Exception as e:
                            print(f"[warn] failed to scrape {href}: {e}")
                    if page_rows:
                        save_jsonl(jsonl_path, page_rows)
                        save_csv(csv_path, page_rows, fieldnames)

                # No Next-clicking: move to the next page number directly
                current_page += 1
                time.sleep(max(1.2, args.sleep))
        finally:
            driver.quit()
    else:
        # --- Existing requests+BS4 pagination path (kept as fallback) ---
        base_params = get_pagination_baseline(session, args.start_page)
        current_page = args.start_page
        current_url = build_advanced_page_url(base_params, current_page) + f"&nocache={int(time.time())}"
        while current_page <= args.end_page and current_url:
            try:
                r = get(current_url, session)
            except Exception as e:
                print(f"[warn] failed to load page {current_page}: {e}")
                fallback = build_advanced_page_url(base_params, current_page)
                try:
                    r = get(fallback, session)
                    current_url = fallback
                except Exception as e2:
                    print(f"[warn] fallback also failed for page {current_page}: {e2}")
                    current_page += 1
                    continue
            links = parse_result_page(r.text)
            if not links:
                print(f"[info] no detail links found on page {current_page}")
            else:
                page_rows = []
                for href in tqdm(links, desc=f"Page {current_page}", unit="rec"):
                    try:
                        rec = scrape_detail(
                            session, href, out_img_dir, args.size_px,
                            only_unrestricted=(not args.keep_restricted),
                            sleep_sec=args.sleep
                        )
                        if rec:
                            page_rows.append(rec)
                    except Exception as e:
                        print(f"[warn] failed to scrape {href}: {e}")
                if page_rows:
                    save_jsonl(jsonl_path, page_rows)
                    save_csv(csv_path, page_rows, fieldnames)
            next_url = find_next_page_url(r.text, current_page)
            if not next_url:
                next_url = build_advanced_page_url(base_params, current_page + 1)
            current_page += 1
            current_url = next_url
            time.sleep(max(1.5, args.sleep))

if __name__ == "__main__":
    main()
    
    
#python3 scraper.py --start_page 1 --end_page 1 --sleep 0.2 --out_dir ./icrc_output --size_px 1920 --keep_restricted

# With Selenium (recommended for reliable pagination):
# python3 scraper.py --selenium --start_page 1 --end_page 3 --sleep 0.8 --out_dir ./icrc_out_test --keep_restricted

#python3 scraper.py --start_page 1    --end_page 636  --sleep 0.55 --out_dir ./icrc_out_w1 --keep_restricted
#python3 scraper.py --start_page 637  --end_page 1271 --sleep 0.6 --out_dir ./icrc_out_w2 --keep_restricted
#python3 scraper.py --start_page 1272 --end_page 1906 --sleep 0.5 --out_dir ./icrc_out_w3 --keep_restricted
#python3 scraper.py --start_page 1907 --end_page 2541 --sleep 0.65 --out_dir ./icrc_out_w4 --keep_restricted
#python3 scraper.py --start_page 2542 --end_page 3176 --sleep 0.75 --out_dir ./icrc_out_w5 --keep_restricted
#python3 scraper.py --start_page 3177 --end_page 3811 --sleep 0.7 --out_dir ./icrc_out_w6 --keep_restricted