import model_training as m
import pandas as pd

def debug(url):
    normalized=m.normalize_url(url)
    parsed=m.urlparse(normalized)
    fr=m.build_url_feature_dict(normalized)
    print('normalized',normalized)
    print('brandScore',fr['BrandSimilarityScore'],'typosquat',fr['LooksLikeTyposquat'])
    row=pd.DataFrame([fr], columns=m.URL_FEATURE_COLUMNS)
    probs=m.model.predict_proba(row)[0]
    classes=list(m.model.classes_)
    if 0 in classes:
        model_prob=float(probs[classes.index(0)])
    else:
        model_prob=1.0-probs[classes.index(1)]
    print('model_prob',model_prob)
    heur=0.0
    heur+=0.20 if fr['IsDomainIP'] else 0.0
    heur+=0.15 if fr['HasObfuscation'] else 0.0
    heur+=0.12 if fr['UsesPunycode'] else 0.0
    heur+=0.14 if fr['HasAtSymbol'] else 0.0
    heur+=0.10 if fr['HasHTTPSTokenInHostname'] else 0.0
    heur+=0.08 if fr['NoOfSuspiciousTokens']>=2 else 0.0
    heur+=0.06 if fr['NoOfSubDomain']>=3 else 0.0
    heur+=0.05 if fr['IsHTTPS']==0 else 0.0
    heur+=0.25 if fr['LooksLikeTyposquat'] else 0.0
    heur+=0.12 if fr['BrandSimilarityScore']>=0.88 else 0.0
    heur=min(1.0,heur)
    print('heur',heur)
    ph=(0.85*model_prob)+(0.15*heur)
    print('ph before guard',ph, 'looks_like_trusted', m._looks_like_trusted_domain(normalized))
    if m._looks_like_trusted_domain(normalized):
        ph=min(ph,0.05)
    elif fr['LooksLikeTyposquat']:
        ph=max(ph,0.8)
    elif fr['BrandSimilarityScore']>=0.92:
        ph=max(ph,0.65)
    print('final ph',ph)

if __name__=='__main__':
    for u in ['www.paypal.com','paypal.com','www.paypa1.com','paypa1.com','https://github.com','github.com']:
        print('---',u)
        debug(u)
