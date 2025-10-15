import yfinance as yf
import numpy as np
import pandas as pd
import math
import matplotlib.pyplot as plt

asset_tickers = ["ADS.DE", "005930.KS", "NKE"]
market_ticker = "^BVSP"       
risk_free_ticker = "^TNX"     
start_date = "2021-01-01"
end_date = "2025-01-01"

def coletar_e_preparar_dados(asset_tickers, market_ticker, risk_free_ticker, start, end):
    """
    Baixa os dados de preços e dividendos, calcula os retornos mensais
    e retorna um DataFrame limpo.
    """
    print("📥 Baixando dados de preços...")
    todos_tickers = asset_tickers + [market_ticker]
    price_data = yf.download(todos_tickers, start=start, end=end, interval="1mo")["Close"]

    print("📥 Baixando dados da taxa livre de risco...")
    rf_data = yf.download(risk_free_ticker, start=start, end=end, interval="1mo")["Close"]

    print("📥 Baixando dados de dividendos...")
    dividendos = {}
    for t in asset_tickers:
        dividendos[t] = yf.Ticker(t).dividends.resample("ME").sum()
    dividendos_df = pd.DataFrame(dividendos)

    retornos = pd.DataFrame()
    for t in asset_tickers:
        preco = price_data[t]
        div = dividendos_df[t].reindex(preco.index).fillna(0)
        retorno = ((preco - preco.shift(1)) + div) / preco.shift(1)
        retornos[t] = retorno

    retornos[market_ticker] = price_data[market_ticker].pct_change()

    retornos = retornos.dropna()
    return retornos, rf_data


def media_manual(vetor):
    return sum(vetor) / len(vetor)

def variancia_manual(vetor):
    m = media_manual(vetor)
    return sum((x - m)**2 for x in vetor) / (len(vetor) - 1)

def desvio_manual(vetor):
    return math.sqrt(variancia_manual(vetor))

def covariancia_manual(v1, v2):
    m1, m2 = media_manual(v1), media_manual(v2)
    return sum((x - m1)*(y - m2) for x, y in zip(v1, v2)) / (len(v1) - 1)

print("\n--- Iniciando Análise CAPM (Capital Asset Pricing Model) ---")
retornos_df, rf_data = coletar_e_preparar_dados(asset_tickers, market_ticker, risk_free_ticker, start_date, end_date)

rf_media_anual = rf_data.mean()
rf_mensal = (1 + rf_media_anual / 100)**(1/12) - 1

rm_medio_mensal = media_manual(retornos_df[market_ticker].tolist())
variancia_mercado = variancia_manual(retornos_df[market_ticker].tolist())

resultados = []
for ticker in asset_tickers:
    print(f"🧮 Calculando Beta e Retorno Esperado para {ticker}...")
    retornos_ativo_list = retornos_df[ticker].tolist()
    retornos_mercado_list = retornos_df[market_ticker].tolist()

    cov_ativo_mercado = covariancia_manual(retornos_ativo_list, retornos_mercado_list)
    beta = cov_ativo_mercado / variancia_mercado

    retorno_capm = rf_mensal + beta * (rm_medio_mensal - rf_mensal)

    
    retorno_historico = media_manual(retornos_ativo_list)

    resultados.append({
        "Ativo": ticker,
        "Beta (β)": round(beta, 4),
        "Retorno Esperado (CAPM) %": round(retorno_capm * 100, 4),
        "Retorno Histórico Médio %": round(retorno_historico * 100, 4)
    })


tabela_resultados = pd.DataFrame(resultados)

print("\n--- Análise CAPM (Capital Asset Pricing Model) ---")
print(f"Período: {start_date} a {end_date}\n")
print(f"Ativo Livre de Risco (Rf) usado: T-Note 10 Anos ({risk_free_ticker})")
print(f"Mercado (Rm) usado: Índice Bovespa ({market_ticker})\n")
print(f"Taxa Livre de Risco Média Mensal (Rf): {rf_mensal*100:.4f}%")
print(f"Retorno Médio Mensal do Mercado (E(Rm)): {rm_medio_mensal*100:.4f}%\n")

print("📊 Resultados Consolidados do CAPM:")
print(tabela_resultados.to_string(index=False))

try:
    tabela_resultados.to_excel("analise_capm.xlsx", index=False)
    print("\n✅ Resultados salvos em 'analise_capm.xlsx'.")
except Exception as e:
    print(f"\n⚠️ Não foi possível salvar o arquivo Excel: {e}")

try:
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(10, 6))
    
    index = np.arange(len(tabela_resultados["Ativo"]))
    bar_width = 0.35
    
    bar1 = ax.bar(index - bar_width/2, tabela_resultados["Retorno Esperado (CAPM) %"], bar_width, label='Retorno Esperado (CAPM)', color='skyblue')
    bar2 = ax.bar(index + bar_width/2, tabela_resultados["Retorno Histórico Médio %"], bar_width, label='Retorno Histórico', color='salmon')
    
    ax.set_ylabel('Retorno Mensal Médio (%)')
    ax.set_title('Retorno Esperado (CAPM) vs. Retorno Histórico')
    ax.set_xticks(index)
    ax.set_xticklabels(tabela_resultados["Ativo"])
    ax.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 6))
    plt.bar(tabela_resultados["Ativo"], tabela_resultados["Beta (β)"], color=['#003f5c', '#7a5195', '#ef5675'])
    plt.axhline(y=1.0, color='red', linestyle='--', label='Beta do Mercado (1.0)')
    plt.title('Beta (β) de Cada Ativo em Relação ao Mercado')
    plt.xlabel('Ativo')
    plt.ylabel('Beta (β)')
    plt.legend()
    plt.tight_layout()
    plt.show()

except Exception as e:
    print(f"\n⚠️ Gráficos não puderam ser gerados. Verifique se a biblioteca 'matplotlib' está instalada. Erro: {e}")