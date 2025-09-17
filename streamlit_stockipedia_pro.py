"""
Stockipedia Pro - Styled version (mobile-friendly)

This file is the same logic as the precise version, with lightweight CSS styling
for nicer tiles and rounded section cards. Designed to be mobile-friendly.
"""

import streamlit as st
import pandas as pd
import numpy as np
import requests
import yfinance as yf
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from datetime import datetime
import math, re

# ---- Styling ----
st.set_page_config(page_title='Stockipedia Pro', layout='wide')
st.markdown(
    """
    <style>
    /* Card wrapper */
    .card {
      background: #ffffff;
      padding: 14px;
      border-radius: 12px;
      box-shadow: 0 2px 10px rgba(0,0,0,0.06);
      margin-bottom: 14px;
    }
    /* Metric box (larger numbers) */
    .metric-text {
      font-size: 20px !important;
      font-weight: 700 !important;
    }
    /* Colored small badges */
    .badge-blue { background:#e8f3ff; padding:6px 10px; border-radius:8px; color:#073b79; display:inline-block; }
    .badge-green { background:#e8f7ed; padding:6px 10px; border-radius:8px; color:#0b5d2e; display:inline-block; }
    .badge-orange { background:#fff4e6; padding:6px 10px; border-radius:8px; color:#7a4a00; display:inline-block; }
    .badge-purple { background:#f3e8ff; padding:6px 10px; border-radius:8px; color:#4b1a75; display:inline-block; }
    /* Small responsive tweaks */
    @media (max-width: 600px) {
      .metric-text { font-size:18px !important; }
      .card { padding:12px; }
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ---- Helper functions (same as precise version) ----
def choose_history_period(horizon_days:int):
    if horizon_days <= 15:
        return '1y'
    if horizon_days <= 90:
        return '2y'
    if horizon_days <= 180:
        return '4y'
    return 'max'

def try_fetch_ticker_variants(ticker: str, period: str='3y', interval: str='1d'):
    attempts = [ticker, ticker + '.NS', ticker + '.BO', ticker + '.NSE', ticker + '.BSE', ticker + '.AX', ticker + '.L']
    for t in attempts:
        try:
            tk = yf.Ticker(t)
            df = tk.history(period=period, interval=interval)
            if df is None or df.empty:
                continue
            df = df[['Open','High','Low','Close','Volume']].copy()
            df.index = pd.to_datetime(df.index)
            return df, t
        except Exception:
            continue
    return pd.DataFrame(), None

def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['SMA_10'] = df['Close'].rolling(window=10).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['EMA_12'] = df['Close'].ewm(span=12, adjust=False).mean()
    df['EMA_26'] = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = df['EMA_12'] - df['EMA_26']
    df['Momentum_10'] = df['Close'] - df['Close'].shift(10)
    delta = df['Close'].diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    roll_up = up.rolling(14).mean()
    roll_down = down.rolling(14).mean()
    rs = roll_up / roll_down
    df['RSI_14'] = 100.0 - (100.0 / (1.0 + rs))
    high_low = df['High'] - df['Low']
    high_close = (df['High'] - df['Close'].shift()).abs()
    low_close = (df['Low'] - df['Close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['ATR_14'] = tr.rolling(14).mean()
    df['Returns'] = df['Close'].pct_change()
    df['Vol_20'] = df['Returns'].rolling(20).std() * np.sqrt(252)
    df = df.dropna()
    return df

def make_features_targets(df: pd.DataFrame, lookback: int = 30, horizon: int = 7):
    feature_cols = ['Close','Volume','SMA_10','SMA_50','EMA_12','EMA_26','MACD','Momentum_10','RSI_14','ATR_14','Vol_20']
    X_list=[]; y_list=[]; idx=[]
    for i in range(lookback, len(df)-horizon+1):
        window = df.iloc[i-lookback:i]
        feats = []
        for col in feature_cols:
            arr = window[col].values
            feats.extend([arr[-1], arr.mean(), arr.std(), arr.min(), arr.max()])
        feats.append((df['Close'].iloc[i-1]-df['Close'].iloc[i-2]) / df['Close'].iloc[i-2])
        X_list.append(feats); y_list.append(df['Close'].iloc[i+horizon-1]); idx.append(df.index[i+horizon-1])
    return np.array(X_list), np.array(y_list), idx

def train_ensemble(X,y):
    gbr = GradientBoostingRegressor(n_estimators=120, learning_rate=0.05, max_depth=3, random_state=42)
    rfr = RandomForestRegressor(n_estimators=120, max_depth=8, random_state=42)
    gbr.fit(X,y); rfr.fit(X,y)
    return {'gbr':gbr,'rfr':rfr}

def predict_ensemble(models, X):
    p1 = models['gbr'].predict(X)
    p2 = models['rfr'].predict(X)
    preds = (p1 + p2)/2.0
    stds = np.std(np.vstack([p1,p2]), axis=0)
    ensemble_conf = 1.0/(1.0 + (stds / (np.abs(preds)+1e-9)))
    return preds, ensemble_conf, p1, p2

def backtest_directional_accuracy(df_ind, lookback, horizon):
    X,y,idx = make_features_targets(df_ind, lookback=lookback, horizon=horizon)
    if len(y) < 40:
        return None
    tscv = TimeSeriesSplit(n_splits=5)
    dir_accs = []
    for train_index, test_index in tscv.split(X):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train); X_test_s = scaler.transform(X_test)
        models = train_ensemble(X_train_s, y_train)
        preds,_,_,_ = predict_ensemble(models, X_test_s)
        dir_pred = np.sign(preds[1:]-preds[:-1]); dir_true = np.sign(y_test[1:]-y_test[:-1])
        dir_accs.append((dir_pred==dir_true).mean())
    return np.mean(dir_accs)

def fetch_fmp_profile_and_ratios(symbol, api_key):
    base='https://financialmodelingprep.com/api/v3'
    try:
        prof = requests.get(f'{base}/profile/{symbol}?apikey={api_key}', timeout=8).json()
        ratios = requests.get(f'{base}/ratios/{symbol}?limit=5&apikey={api_key}', timeout=8).json()
        return {'profile':prof, 'ratios':ratios}
    except Exception:
        return None

def fetch_fmp_news(symbol, api_key, limit=10):
    if not api_key: return []
    base='https://financialmodelingprep.com/api/v3'
    try:
        resp = requests.get(f'{base}/stock_news?tickers={symbol}&limit={limit}&apikey={api_key}', timeout=8)
        if resp.status_code==200: return resp.json()
    except Exception:
        pass
    return []

def fetch_yf_news(used_ticker):
    try:
        tk = yf.Ticker(used_ticker)
        news = getattr(tk, 'news', None)
        if news and isinstance(news, list): return news
    except Exception:
        pass
    return []

def extract_news_signals(news_items):
    signals = {'mou':False,'govt':False,'deals':False,'positive_count':0,'negative_count':0,'snippets':[]}
    pos_words = ['signed','wins','award','positive','expand','gain','partner','growth','boost']
    neg_words = ['loss','delay','decline','suspend','downgrade','cut']
    for it in news_items:
        if not isinstance(it, dict):
            title = it.get('title') if hasattr(it,'get') else str(it)
            body = title
        else:
            title = it.get('title','') or ''
            body = (it.get('text','') or '') + ' ' + title
        text = (title + ' ' + body).lower()
        signals['snippets'].append({'title': title, 'text': body[:300]})
        if re.search(r'\\bmou\\b', text) or 'memorandum' in text:
            signals['mou'] = True
        if 'government' in text or 'govt' in text or 'goi' in text:
            signals['govt'] = True
        if 'deal' in text or 'contract' in text or 'agreement' in text or 'partner' in text:
            signals['deals'] = True
        for w in pos_words:
            if w in text: signals['positive_count'] += 1
        for w in neg_words:
            if w in text: signals['negative_count'] += 1
    return signals

def compute_fundamentals_score(fmp_data):
    if not fmp_data: return np.nan
    score = 50.0
    try:
        profile = fmp_data.get('profile', []); ratios = fmp_data.get('ratios', [])
        if profile and isinstance(profile, list) and len(profile)>0:
            prof = profile[0]; mktcap = prof.get('mktCap', None)
            if isinstance(mktcap, (int,float)):
                if mktcap > 5e10: score += 5
                elif mktcap > 1e10: score += 2
        if ratios and isinstance(ratios, list) and len(ratios)>0:
            latest = ratios[0]
            try:
                revenue_growth = float(latest.get('revenueGrowth',0) or 0)
                if revenue_growth > 0.15: score += 8
                elif revenue_growth > 0.05: score += 4
            except: pass
            try:
                net_margin = float(latest.get('netProfitMargin',0) or 0)
                if net_margin > 0.15: score += 8
                elif net_margin > 0.05: score += 4
            except: pass
            try:
                debtEquity = float(latest.get('debtEquityRatio',0) or 0)
                if debtEquity < 0.5: score += 6
                elif debtEquity < 1.0: score += 2
            except: pass
            try:
                roe = float(latest.get('returnOnEquity',0) or 0)
                if roe > 0.15: score += 8
                elif roe > 0.08: score += 3
            except: pass
    except Exception:
        pass
    return round(max(0, min(100, score)),1)

def compute_composite_confidence(ensemble_conf, backtest_acc, fundamentals_score, news_signals):
    if backtest_acc is None:
        w_back=0.0; w_ens=0.7; w_fund=0.2; w_news=0.1
    else:
        w_back=0.45; w_ens=0.35; w_fund=0.15; w_news=0.05
    ens = float(ensemble_conf) if ensemble_conf is not None else 0.0
    back = float(backtest_acc) if backtest_acc is not None else 0.0
    fund = 0.5 if math.isnan(fundamentals_score) else fundamentals_score/100.0
    news_boost = 0.0
    if news_signals.get('mou'): news_boost += 0.03
    if news_signals.get('govt'): news_boost += 0.03
    if news_signals.get('deals'): news_boost += 0.02
    pos = news_signals.get('positive_count',0); neg = news_signals.get('negative_count',0)
    if pos+neg>0:
        news_boost += max(-0.05, min(0.05, (pos-neg)/(pos+neg)*0.03))
    comp = w_back*back + w_ens*ens + w_fund*fund + w_news*news_boost
    return float(np.clip(comp, 0, 1))

def build_recommendation(current_price, predicted_price, confidence, fundamentals_score, holding_period_days):
    try:
        current_price = float(current_price); predicted_price = float(predicted_price)
    except Exception:
        return None
    implied = (predicted_price - current_price)/current_price*100.0 if current_price else 0.0
    conf_pct = confidence*100.0 if confidence is not None else 0.0
    if implied > 8 and conf_pct >= 70 and (not math.isnan(fundamentals_score) and fundamentals_score>=55):
        dec = 'STRONG BUY'
        reason = f"Model expects strong upside {implied:.2f}% in ~{holding_period_days} days, confidence {conf_pct:.2f}%, fundamentals healthy."
    elif implied > 3 and conf_pct >= 55:
        dec = 'BUY'
        reason = f"Model expects upside {implied:.2f}% with moderate confidence {conf_pct:.2f}%."
    elif implied > -1 and implied <=3 and conf_pct >= 50:
        dec = 'HOLD'
        reason = f"Model expects little change ({implied:.2f}%), consider holding if already invested."
    else:
        dec = 'SELL'
        reason = f"Model expects limited or negative return ({implied:.2f}%). Consider reducing exposure."
    buy_at = round(current_price * (0.98 if dec!='STRONG BUY' else 0.985),2)
    sell_at = round(predicted_price * (1.02 if dec.startswith('BUY') else 0.98),2)
    hold_value = round(current_price,2)
    stop_loss = round(current_price * 0.95,2)
    return {'decision':dec, 'reason':reason, 'buy_at':buy_at, 'sell_at':sell_at, 'hold_value':hold_value, 'stop_loss':stop_loss, 'implied_return_pct':round(implied,2), 'confidence_pct':round(conf_pct,2), 'holding_period_days':holding_period_days}

# ---- Streamlit UI ----
st.title('Stockipedia Pro')

with st.sidebar:
    st.header('Inputs')
    st.write('Enter only the ticker symbol (no exchange suffix).')
    ticker = st.text_input('Stock symbol', value='TCS').strip().upper()
    fmp_api_key = st.text_input('FinancialModelingPrep API Key (optional)', value='').strip()
    horizon_choice = st.selectbox('Time horizon', options=['3-15 days (Shortest term)', '1-3 months (Short term)', '3-6 months (Mid term)', '1-3 years (Long term)'], index=1)
    show_backtest = st.checkbox('Show backtest accuracy (recommended)', value=True)
    run = st.button('Run Prediction')

horizon_map = {'3-15 days (Shortest term)':7, '1-3 months (Short term)':45, '3-6 months (Mid term)':120, '1-3 years (Long term)':365}
horizon_days = horizon_map[horizon_choice]

if run:
    if not ticker:
        st.error('Please enter a ticker symbol.')
    else:
        st.info('Fetching data and running models...')
        period = choose_history_period(horizon_days)
        df, used_ticker = try_fetch_ticker_variants(ticker, period=period, interval='1d')
        if df.empty:
            st.error('Price data not found. Try a different ticker.')
        else:
            try:
                df_ind = add_technical_indicators(df)
            except Exception as e:
                st.error('Failed to compute indicators: '+str(e))
                df_ind = df.copy(); df_ind['Momentum_10'] = df_ind['Close'] - df_ind['Close'].shift(10)
            last_close = float(df_ind['Close'].iloc[-1])
            X,y,idx = make_features_targets(df_ind, lookback=30, horizon=horizon_days)
            predicted_price = None; ensemble_conf=None; p1=None; p2=None; backtest_acc=None; fundamentals_score=np.nan; news_signals={}; news_items=[]
            if len(y) >= 12:
                scaler = StandardScaler(); X_s = scaler.fit_transform(X)
                models = train_ensemble(X_s, y); X_last = X_s[-1].reshape(1,-1)
                preds, ensemble_conf, p1, p2 = predict_ensemble(models, X_last)
                predicted_price = float(preds[0])
                if show_backtest:
                    backtest_acc = backtest_directional_accuracy(df_ind, lookback=30, horizon=horizon_days)
                base_symbol = (used_ticker.split('.')[0] if used_ticker else ticker).upper()
                if fmp_api_key:
                    fmp_profile = fetch_fmp_profile_and_ratios(base_symbol, fmp_api_key)
                    if fmp_profile:
                        fundamentals_score = compute_fundamentals_score(fmp_profile)
                    news_items = fetch_fmp_news(base_symbol, fmp_api_key, limit=10)
                if (not news_items) and used_ticker:
                    news_items = fetch_yf_news(used_ticker)[:10] if fetch_yf_news(used_ticker) else []
                news_signals = extract_news_signals(news_items)
                comp_conf = compute_composite_confidence(float(ensemble_conf[0]) if ensemble_conf is not None else 0.0, backtest_acc, fundamentals_score, news_signals)
                confidence = comp_conf
                rec = build_recommendation(last_close, predicted_price, confidence, fundamentals_score if not math.isnan(fundamentals_score) else 50, horizon_days)
            else:
                st.warning('Not enough data to train model reliably; showing simple current price and momentum.')
                rec = None; predicted_price = None; confidence = 0.0; news_items=[]
            # === Output ===
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('### Output (simple, explained)')
            # top metrics row with badges
            c1,c2,c3,c4 = st.columns(4)
            c1.markdown(f"<div class='badge-blue'><div class='metric-text'>Current price<br>₹{last_close:,.2f}</div></div>", unsafe_allow_html=True)
            if predicted_price is not None:
                delta_val = predicted_price - last_close
                # colored badge for predicted depending on direction
                if delta_val >= 0:
                    c2.markdown(f\"<div class='badge-green'><div class='metric-text'>Predicted<br>₹{predicted_price:,.2f}<br>Δ ₹{delta_val:+.2f}</div></div>\", unsafe_allow_html=True)
                else:
                    c2.markdown(f\"<div style='background:#fdecea;padding:6px;border-radius:8px;color:#8b1c1c;display:inline-block;'><div class='metric-text'>Predicted<br>₹{predicted_price:,.2f}<br>Δ ₹{delta_val:+.2f}</div></div>\", unsafe_allow_html=True)
            else:
                c2.markdown(\"<div class='badge-green'><div class='metric-text'>Predicted<br>N/A</div></div>\", unsafe_allow_html=True)
            c3.markdown(f\"<div class='badge-orange'><div class='metric-text'>Momentum (10d)<br>{df_ind['Momentum_10'].iloc[-1]:.2f}</div></div>\", unsafe_allow_html=True)
            c4.markdown(f\"<div class='badge-purple'><div class='metric-text'>Fundamentals<br>{fundamentals_score if not math.isnan(fundamentals_score) else 'N/A'}</div></div>\", unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
            # Confidence and implied return card
            st.markdown('<div class="card">', unsafe_allow_html=True)
            if predicted_price is not None:
                implied = (predicted_price - last_close)/last_close*100.0
                try:
                    preds_all, confs_all, _, _ = predict_ensemble(models, scaler.transform(X))
                    resid = np.abs(preds_all - y); std_resid = np.std(resid) if len(resid)>0 else 0.0
                    ci_low = predicted_price - 1.96 * std_resid; ci_high = predicted_price + 1.96 * std_resid
                except Exception:
                    ci_low = predicted_price * 0.98; ci_high = predicted_price * 1.02
                st.markdown('### Confidence & Prediction')
                st.write(f"**Implied return:** {implied:.2f}%   |   **Confidence:** {round(confidence*100,2)}%")
                st.write(f"**Predicted price 95% CI:** ₹{ci_low:,.2f} — ₹{ci_high:,.2f}")
                # breakdown
                st.write('Confidence breakdown:')
                st.write(f"- Ensemble agreement: {round((ensemble_conf[0]*100) if ensemble_conf is not None else 0.0,2)}%")
                if backtest_acc is not None:
                    st.write(f"- Backtest directional accuracy: {round(backtest_acc*100,2)}%")
                else:
                    st.write("- Backtest directional accuracy: Not enough history")
                if not math.isnan(fundamentals_score):
                    st.write(f"- Fundamentals contribution: {fundamentals_score:.1f}/100")
            st.markdown('</div>', unsafe_allow_html=True)
            # Recommendation card
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('### Recommendation')
            if rec:
                st.write(f"**{rec['decision']}** — {rec['reason']}")
                st.write(f"- Suggested BUY at or below: ₹{rec['buy_at']}")
                st.write(f"- Suggested SELL target: ₹{rec['sell_at']}")
                st.write(f"- Suggested HOLD value: ₹{rec['hold_value']}")
                st.write(f"- Suggested STOP LOSS: ₹{rec['stop_loss']}")
                st.write(f"- Suggested holding period: ~{rec['holding_period_days']} days")
            else:
                st.write("No recommendation available (not enough data).")
            st.markdown('</div>', unsafe_allow_html=True)
            # News card
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('### Current affairs summary')
            if news_items:
                if news_signals.get('mou') or news_signals.get('govt') or news_signals.get('deals'):
                    st.write("Key items found:")
                    if news_signals.get('mou'):
                        st.write("- Mentions of MOU / memorandum found.")
                    if news_signals.get('govt'):
                        st.write("- Mentions of Government / GOI present in news.")
                    if news_signals.get('deals'):
                        st.write("- Mentions of deals / contracts / partnerships found.")
                for it in news_items[:5]:
                    title = it.get('title') if isinstance(it, dict) else (it.get('title') if hasattr(it,'get') else str(it))
                    date = it.get('publishedDate','') if isinstance(it, dict) else ''
                    text = (it.get('text','') if isinstance(it, dict) else '') or ''
                    st.write(f"- {date}: {title}")
                    if text:
                        st.write("  " + (text[:200] + '...' if len(text)>200 else text))
            else:
                st.write("No recent news found via FMP or Yahoo. Provide a valid FMP API key for better coverage.")
            st.markdown('</div>', unsafe_allow_html=True)
            # Backtest card
            st.markdown('<div class="card">', unsafe_allow_html=True)
            if backtest_acc is not None:
                pct = round(backtest_acc*100,2)
                if pct >= 80.0:
                    st.success(f"Estimated historical directional accuracy: {pct}% (meets 80% target)")
                else:
                    st.warning(f"Estimated historical directional accuracy: {pct}% (below 80% threshold)")
            else:
                st.info("Not enough history to compute reliable backtest accuracy.")
            st.markdown('</div>', unsafe_allow_html=True)
            st.info("Stockipedia Pro is a prototype. This is not financial advice. Use stop-loss and manage risk.")
