import json
import ipaddress
import re
from difflib import SequenceMatcher
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
MODEL_FILE = PROJECT_ROOT / "rf_url_model.joblib"

URL_FEATURE_COLUMNS = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "URLSimilarityIndex",
    "CharContinuationRate",
    "TLDLegitimateProb",
    "URLCharProb",
    "TLDLength",
    "NoOfSubDomain",
    "NoOfDotsInURL",
    "HostnameLength",
    "PathLength",
    "QueryLength",
    "NoOfDashInHostname",
    "HasPortInURL",
    "HasAtSymbol",
    "UsesPunycode",
    "NoOfParameters",
    "HasHTTPSTokenInHostname",
    "NoOfPercentEncodedChars",
    "NoOfSuspiciousTokens",
    "SuspiciousTokenScore",
    "BrandSimilarityScore",
    "LooksLikeTyposquat",
    "DigitSubstitutionCount",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
    "Bank",
    "Pay",
    "Crypto",
    "HasLogin",
    "HasVerify",
    "HasUpdate",
    "HasAccount",
    "HasSecure",
    "HasPassword",
]

MODEL_VERSION = 3
MODEL_VERSION = 4

COMMON_GOOD_TLDS = {
    "com",
    "org",
    "net",
    "edu",
    "gov",
    "mil",
    "int",
    "co",
    "io",
    "app",
    "dev",
    "in",
    "uk",
    "de",
    "fr",
    "ca",
    "au",
}

TRUSTED_BASE_DOMAINS = {
    "google.com",
    "paypal.com",
    "youtube.com",
    "gmail.com",
    "microsoft.com",
    "office.com",
    "outlook.com",
    "github.com",
    "apple.com",
    "amazon.com",
    "wikipedia.org",
}

SUSPICIOUS_TOKENS = {
    "login",
    "verify",
    "update",
    "secure",
    "account",
    "password",
    "bank",
    "billing",
    "wallet",
    "crypto",
    "support",
    "unlock",
    "recover",
    "signin",
}

KNOWN_BRANDS = {
    "paypal",
    "google",
    "microsoft",
    "apple",
    "amazon",
    "facebook",
    "instagram",
    "twitter",
    "github",
    "linkedin",
    "netflix",
    "bank",
    "wallet",
    "binance",
    "coinbase",
    "stripe",
    "wise",
    "spotify",
    "youtube",
    "outlook",
    "office",
    "paypal.com",
    "google.com",
    "microsoft.com",
    "apple.com",
    "amazon.com",
    "facebook.com",
    "github.com",
}

DIGIT_TO_LETTER_MAP = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t"})


def _safe_int(value):
    return int(bool(value))


def normalize_url(url):
    raw = (url or "").strip()
    if not raw:
        return ""

    normalized = raw
    if "://" not in normalized:
        normalized = "https://" + normalized

    parsed_url = urlparse(normalized)
    scheme = (parsed_url.scheme or "https").lower()
    netloc = (parsed_url.netloc or "").lower()

    if not netloc and parsed_url.path:
        # Handles inputs like "example.com" after auto-scheme insertion edge cases.
        netloc = parsed_url.path.lower()
        path = ""
    else:
        path = parsed_url.path or ""

    rebuilt = parsed_url._replace(
        scheme=scheme,
        netloc=netloc,
        path=path,
        fragment="",
    )
    return rebuilt.geturl().strip()


def _extract_domain_parts(url):
    parsed_url = urlparse(normalize_url(url))
    hostname = (parsed_url.hostname or "").lower()
    path = parsed_url.path or ""
    query = parsed_url.query or ""
    host_parts = [part for part in hostname.split(".") if part]
    tld = host_parts[-1] if host_parts else ""
    return parsed_url, hostname, tld, path, query


def _is_ip_address(hostname):
    try:
        ipaddress.ip_address(hostname)
        return 1
    except ValueError:
        return 0


def _max_consecutive_run(text):
    if not text:
        return 0
    max_run = 1
    current_run = 1
    for index in range(1, len(text)):
        if text[index] == text[index - 1]:
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 1
    return max_run


def _legitimate_tld_probability(tld):
    if tld in COMMON_GOOD_TLDS:
        return 0.9
    if not tld:
        return 0.2
    return 0.4


def _count_suspicious_tokens(text):
    parts = re.split(r"[^a-z0-9]+", text.lower())
    tokens = [token for token in parts if token]
    return sum(token in SUSPICIOUS_TOKENS for token in tokens)


def _domain_core(hostname):
    host_parts = [part for part in hostname.lower().split(".") if part]
    if len(host_parts) < 2:
        return hostname.lower()
    return host_parts[-2]


def _brand_similarity_features(hostname):
    core = _domain_core(hostname)
    normalized_core = core.translate(DIGIT_TO_LETTER_MAP)
    best_similarity = 0.0
    digit_substitutions = sum(character.isdigit() for character in core)

    for brand in KNOWN_BRANDS:
        similarity = max(
            SequenceMatcher(None, core, brand).ratio(),
            SequenceMatcher(None, normalized_core, brand).ratio(),
        )
        best_similarity = max(best_similarity, similarity)

    looks_like_typosquat = _safe_int(best_similarity >= 0.84 and core not in KNOWN_BRANDS)
    return round(best_similarity, 4), looks_like_typosquat, digit_substitutions


def _levenshtein_distance(a: str, b: str) -> int:
    # classic DP Levenshtein
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    la, lb = len(a), len(b)
    dp = list(range(lb + 1))
    for i in range(1, la + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, lb + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[lb]


def _analyze_tokens_and_brand_similarity(normalized_url, hostname, path, query):
    analysis_items = []
    # extract tokens from path and query
    tokens = re.split(r"[^a-z0-9]+", (path + " " + query).lower())
    tokens = [t for t in tokens if t]

    # suspicious tokens in path/query
    suspicious_found = [t for t in tokens if t in SUSPICIOUS_TOKENS]
    if suspicious_found:
        analysis_items.append(f"Suspicious keywords in path/query: {', '.join(sorted(set(suspicious_found)))}.")

    # brand-like tokens in path/query
    brand_hits = [t for t in tokens if any(b in t for b in KNOWN_BRANDS)]
    if brand_hits:
        analysis_items.append(f"Brand-like tokens in path/query: {', '.join(sorted(set(brand_hits)))}.")

    # edit distance to brands for hostname core
    core = _domain_core(hostname)
    best_brand = None
    best_norm_sim = 0.0
    best_dist = None
    for brand in KNOWN_BRANDS:
        # compare core vs brand name (strip tld)
        bname = brand.split('.')[0]
        dist = _levenshtein_distance(core, bname)
        maxlen = max(1, len(core), len(bname))
        norm_sim = 1.0 - (dist / maxlen)
        if norm_sim > best_norm_sim:
            best_norm_sim = norm_sim
            best_brand = bname
            best_dist = dist

    if best_brand and best_norm_sim >= 0.7:
        analysis_items.append(f"Hostname core '{core}' is similar to brand '{best_brand}' (sim={best_norm_sim:.2f}, dist={best_dist}).")

    return analysis_items, tokens, best_norm_sim


def _base_domain(hostname):
    host_parts = [part for part in hostname.lower().split(".") if part]
    if len(host_parts) < 2:
        return hostname.lower()
    return ".".join(host_parts[-2:])


def _looks_like_trusted_domain(url):
    parsed_url, hostname, _, _, _ = _extract_domain_parts(url)
    if not hostname:
        return False
    if parsed_url.scheme.lower() != "https":
        return False
    if _is_ip_address(hostname):
        return False
    if "@" in url or "%25" in url.lower():
        return False

    base_domain = _base_domain(hostname)
    if base_domain not in TRUSTED_BASE_DOMAINS:
        return False

    return hostname == base_domain or hostname.endswith("." + base_domain)


def build_url_feature_dict(url):
    normalized_url = normalize_url(url)
    parsed_url, hostname, tld, path, query = _extract_domain_parts(normalized_url)
    url_length = len(normalized_url)
    letters_in_url = sum(character.isalpha() for character in normalized_url)
    digits_in_url = sum(character.isdigit() for character in normalized_url)
    equals_count = normalized_url.count("=")
    question_count = normalized_url.count("?")
    ampersand_count = normalized_url.count("&")
    dot_count = normalized_url.count(".")
    other_special_chars = sum(character in "-_.@#%/.:~" for character in normalized_url)
    percent_encoded_chars = normalized_url.count("%")
    obfuscated_chars = sum(character in "%@" for character in normalized_url) + normalized_url.count("-")
    max_run = _max_consecutive_run(normalized_url)
    url_char_prob = letters_in_url / url_length if url_length else 0
    letter_ratio = letters_in_url / url_length if url_length else 0
    digit_ratio = digits_in_url / url_length if url_length else 0
    special_ratio = (equals_count + question_count + ampersand_count + other_special_chars) / url_length if url_length else 0
    no_of_subdomain = max(len([part for part in hostname.split(".") if part]) - 2, 0)
    is_https = _safe_int(parsed_url.scheme.lower() == "https")
    domain = hostname
    url_similarity_index = SequenceMatcher(None, domain, normalized_url.lower()).ratio() * 100 if domain else 0
    char_continuation_rate = max_run / url_length if url_length else 0
    tld_legitimate_prob = _legitimate_tld_probability(tld)
    has_obfuscation = _safe_int(obfuscated_chars > 0 or "%25" in normalized_url.lower() or "@" in normalized_url)
    obfuscation_ratio = obfuscated_chars / url_length if url_length else 0
    suspicious_tokens = _count_suspicious_tokens(normalized_url)
    brand_similarity_score, looks_like_typosquat, digit_substitution_count = _brand_similarity_features(hostname)

    base_text = (normalized_url + " " + hostname + " " + path + " " + query).lower()
    has_https_token_in_hostname = _safe_int("https" in hostname or "http" in hostname)
    no_of_parameters = 0 if not query else query.count("=")
    no_of_dash_in_hostname = hostname.count("-")
    suspicious_token_score = suspicious_tokens / max(1, len(SUSPICIOUS_TOKENS))

    return {
        "URLLength": url_length,
        "DomainLength": len(domain),
        "IsDomainIP": _is_ip_address(hostname),
        "URLSimilarityIndex": round(url_similarity_index, 4),
        "CharContinuationRate": round(char_continuation_rate, 4),
        "TLDLegitimateProb": round(tld_legitimate_prob, 4),
        "URLCharProb": round(url_char_prob, 4),
        "TLDLength": len(tld),
        "NoOfSubDomain": no_of_subdomain,
        "NoOfDotsInURL": dot_count,
        "HostnameLength": len(hostname),
        "PathLength": len(path),
        "QueryLength": len(query),
        "NoOfDashInHostname": no_of_dash_in_hostname,
        "HasPortInURL": _safe_int(parsed_url.port is not None),
        "HasAtSymbol": _safe_int("@" in normalized_url),
        "UsesPunycode": _safe_int("xn--" in hostname),
        "NoOfParameters": no_of_parameters,
        "HasHTTPSTokenInHostname": has_https_token_in_hostname,
        "NoOfPercentEncodedChars": percent_encoded_chars,
        "NoOfSuspiciousTokens": suspicious_tokens,
        "SuspiciousTokenScore": round(suspicious_token_score, 4),
        "BrandSimilarityScore": brand_similarity_score,
        "LooksLikeTyposquat": looks_like_typosquat,
        "DigitSubstitutionCount": digit_substitution_count,
        "HasObfuscation": has_obfuscation,
        "NoOfObfuscatedChar": obfuscated_chars,
        "ObfuscationRatio": round(obfuscation_ratio, 4),
        "NoOfLettersInURL": letters_in_url,
        "LetterRatioInURL": round(letter_ratio, 4),
        "NoOfDegitsInURL": digits_in_url,
        "DegitRatioInURL": round(digit_ratio, 4),
        "NoOfEqualsInURL": equals_count,
        "NoOfQMarkInURL": question_count,
        "NoOfAmpersandInURL": ampersand_count,
        "NoOfOtherSpecialCharsInURL": other_special_chars,
        "SpacialCharRatioInURL": round(special_ratio, 4),
        "IsHTTPS": is_https,
        "Bank": _safe_int("bank" in base_text),
        "Pay": _safe_int("pay" in base_text),
        "Crypto": _safe_int("crypto" in base_text),
        "HasLogin": _safe_int("login" in base_text or "signin" in base_text),
        "HasVerify": _safe_int("verify" in base_text or "verification" in base_text),
        "HasUpdate": _safe_int("update" in base_text),
        "HasAccount": _safe_int("account" in base_text or "accounts" in base_text),
        "HasSecure": _safe_int("secure" in base_text or "security" in base_text),
        "HasPassword": _safe_int("password" in base_text),
    }


def build_feature_frame(urls):
    rows = [build_url_feature_dict(url) for url in urls]
    return pd.DataFrame(rows, columns=URL_FEATURE_COLUMNS)


def train_model(urls, labels):
    features = build_feature_frame(urls)
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels if labels.nunique() > 1 else None,
    )
    base_model = RandomForestClassifier(
        n_estimators=500,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        max_features="sqrt",
    )
    model = CalibratedClassifierCV(base_model, method="sigmoid", cv=3)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    return model, accuracy


print("Loading dataset...")

df = pd.read_csv("Phishing_URL_Dataset.csv")
training_data = df[["URL", "label"]].dropna().copy()
training_data["URL"] = training_data["URL"].astype(str)

if MODEL_FILE.exists():
    saved = joblib.load(MODEL_FILE)
    if saved.get("version") == MODEL_VERSION and saved.get("features") == URL_FEATURE_COLUMNS:
        model = saved["model"]
        print("Loaded cached model from rf_url_model.joblib")
    else:
        model, accuracy = train_model(training_data["URL"], training_data["label"])
        print("\nModel Trained Successfully")
        print(f"Accuracy: {accuracy * 100:.2f}%")
        joblib.dump({"model": model, "version": MODEL_VERSION, "features": URL_FEATURE_COLUMNS}, MODEL_FILE)
else:
    model, accuracy = train_model(training_data["URL"], training_data["label"])
    print("\nModel Trained Successfully")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    joblib.dump({"model": model, "version": MODEL_VERSION, "features": URL_FEATURE_COLUMNS}, MODEL_FILE)


def predict_url(url):
    normalized_url = normalize_url(url)
    parsed_url = urlparse(normalized_url)
    if not parsed_url.hostname:
        return {
            "prediction": "Invalid URL",
            "score": 0.0,
            "confidence": 0.0,
            "normalized_url": normalized_url,
            "riskLevel": "unknown",
            "analysis": ["Could not extract a valid hostname from the input."],
        }

    feature_row = build_url_feature_dict(normalized_url)
    row = pd.DataFrame([feature_row], columns=URL_FEATURE_COLUMNS)
    model_prob = 0.0
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(row)[0]
        classes = list(model.classes_)
        # label 0 => phishing, label 1 => legitimate
        if 0 in classes:
            model_prob = float(probs[classes.index(0)])
        elif 1 in classes:
            model_prob = float(1.0 - probs[classes.index(1)])
        else:
            model_prob = float(max(probs))
        phishing_probability = model_prob
    else:
        pred = model.predict(row)[0]
        phishing_probability = 1.0 if int(pred) == 0 else 0.0

    heuristic_risk = 0.0
    heuristic_risk += 0.20 if feature_row["IsDomainIP"] else 0.0
    heuristic_risk += 0.15 if feature_row["HasObfuscation"] else 0.0
    heuristic_risk += 0.12 if feature_row["UsesPunycode"] else 0.0
    heuristic_risk += 0.14 if feature_row["HasAtSymbol"] else 0.0
    heuristic_risk += 0.10 if feature_row["HasHTTPSTokenInHostname"] else 0.0
    heuristic_risk += 0.08 if feature_row["NoOfSuspiciousTokens"] >= 2 else 0.0
    heuristic_risk += 0.06 if feature_row["NoOfSubDomain"] >= 3 else 0.0
    heuristic_risk += 0.05 if feature_row["IsHTTPS"] == 0 else 0.0
    heuristic_risk += 0.25 if feature_row["LooksLikeTyposquat"] else 0.0
    heuristic_risk += 0.12 if feature_row["BrandSimilarityScore"] >= 0.88 else 0.0
    heuristic_risk = min(1.0, heuristic_risk)

    phishing_probability = (0.85 * phishing_probability) + (0.15 * heuristic_risk)

    # Debug logging for server-side requests (helps trace discrepancies)
    try:
        print(f"[DEBUG] model.classes_={list(model.classes_)}, model_prob={model_prob:.6f}, heuristic={heuristic_risk:.6f}, ph_after_blend={phishing_probability:.6f}")
    except Exception:
        pass

    phishing_probability = max(0.0, min(1.0, phishing_probability))
    confidence = min(100.0, abs(phishing_probability - 0.5) * 200)
    risk_level = "high" if phishing_probability >= 0.75 else "medium" if phishing_probability >= 0.4 else "low"

    analysis = []
    if feature_row["IsHTTPS"] == 0:
        analysis.append("URL is not using HTTPS.")
    if feature_row["IsDomainIP"] == 1:
        analysis.append("Domain is an IP address.")
    if feature_row["HasObfuscation"] == 1:
        analysis.append("Obfuscation characters or encoding detected.")
    if feature_row["NoOfSuspiciousTokens"] > 0:
        analysis.append("Suspicious security-related keywords found in the URL.")
    if feature_row["NoOfSubDomain"] >= 3:
        analysis.append("High number of subdomains detected.")
    if feature_row["LooksLikeTyposquat"] == 1:
        analysis.append("Domain closely resembles a known brand.")
    if feature_row["BrandSimilarityScore"] >= 0.88:
        analysis.append("High brand similarity detected.")
    # Token and path analysis
    parsed = urlparse(normalized_url)
    path = parsed.path or ""
    query = parsed.query or ""
    token_analysis, tokens, token_brand_sim = _analyze_tokens_and_brand_similarity(normalized_url, parsed.hostname or "", path, query)
    analysis.extend(token_analysis)
    # if path contains brand tokens or suspicious tokens, nudge score
    if any(t in SUSPICIOUS_TOKENS for t in tokens):
        phishing_probability = max(phishing_probability, 0.6)
    if token_brand_sim >= 0.85:
        phishing_probability = max(phishing_probability, 0.78)

    # Debug: after token/brand boosts (before typosquat/brand final boosts)
    try:
        print(f"[DEBUG2] token_brand_sim={token_brand_sim:.6f}, tokens={tokens}, BrandSimilarityScore={feature_row['BrandSimilarityScore']:.4f}, LooksLikeTyposquat={feature_row['LooksLikeTyposquat']}, ph_before_typosquat={phishing_probability:.6f}")
    except Exception:
        pass

    # Typosquat / brand boosts (apply before final trusted-domain clamp)
    if feature_row["LooksLikeTyposquat"]:
        phishing_probability = max(phishing_probability, 0.8)
    elif feature_row["BrandSimilarityScore"] >= 0.92:
        phishing_probability = max(phishing_probability, 0.65)

    # Final trusted-domain guardrail: exact high-reputation HTTPS domains are clamped low
    if _looks_like_trusted_domain(normalized_url):
        phishing_probability = min(phishing_probability, 0.05)
    try:
        print(f"[DEBUG3] after_typosquat_boost={phishing_probability:.6f}, trusted_clamp_applied={_looks_like_trusted_domain(normalized_url)}")
    except Exception:
        pass
    if not analysis:
        analysis.append("No major phishing indicators detected in lexical URL analysis.")

    return {
        "prediction": "Phishing Website" if phishing_probability >= 0.5 else "Safe Website",
        "score": round(phishing_probability * 100, 2),
        "confidence": round(confidence, 2),
        "normalized_url": normalized_url,
        "riskLevel": risk_level,
        "analysis": analysis,
    }


class PhishingRequestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FRONTEND_DIR), **kwargs)

    def _set_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def end_headers(self):
        self._set_cors_headers()
        super().end_headers()

    def do_GET(self):
        if self.path == "/":
            self.path = "/index.html"
        return super().do_GET()

    def do_OPTIONS(self):
        if self.path != "/predict":
            self.send_error(404, "Not Found")
            return

        self.send_response(204)
        self.end_headers()

    def do_POST(self):
        if self.path != "/predict":
            self.send_error(404, "Not Found")
            return

        content_length = int(self.headers.get("Content-Length", 0))
        raw_body = self.rfile.read(content_length).decode("utf-8")

        try:
            payload = json.loads(raw_body)
        except json.JSONDecodeError:
            self.send_error(400, "Invalid JSON")
            return

        url = payload.get("url", "").strip()
        if not url:
            self.send_error(400, "URL is required")
            return

        response_body = json.dumps(predict_url(url)).encode("utf-8")

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response_body)))
        self.end_headers()
        self.wfile.write(response_body)


if __name__ == "__main__":
    server_address = ("127.0.0.1", 5000)
    httpd = HTTPServer(server_address, PhishingRequestHandler)
    print("Frontend connected. Open http://127.0.0.1:5000 in your browser.")
    httpd.serve_forever()
