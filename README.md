# =========================================================
# IMPORTAÇÃO DAS BIBLIOTECAS
# =========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import pearsonr
from scipy.stats import spearmanr
from scipy.stats import zscore

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from statsmodels.tsa.seasonal import seasonal_decompose

import warnings
warnings.filterwarnings('ignore')

plt.rcParams['figure.figsize'] = (14,6)
plt.style.use('ggplot')

# =========================================================
# LEITURA DO ARQUIVO DIRETAMENTE DA PASTA DO COLAB
# =========================================================

# Coloque o arquivo .csv na pasta Files do Colab
# e altere o nome abaixo se necessário

arquivo = '/dados_completos.csv'

print('📥 Lendo dados...')

df = pd.read_csv(arquivo)

# =========================================================
# REMOVER PRIMEIRO REGISTRO
# =========================================================

print('🗑️ Removendo primeiro registro...')

df = df.iloc[1:].reset_index(drop=True)

# =========================================================
# TRATAMENTO DOS DADOS
# =========================================================

print('\\n🧹 Tratando dados...')

# Conversão da data

df['DATA'] = pd.to_datetime(df['DATA'])

# Ordenar por data

df = df.sort_values('DATA')

# Criar colunas auxiliares

df['ANO'] = df['DATA'].dt.year
df['MES'] = df['DATA'].dt.month
df['NOME_MES'] = df['DATA'].dt.month_name()

print('\\n✅ Dados carregados com sucesso!')
print(df.head())

# =========================================================
# VISÃO GERAL DOS DADOS
# =========================================================

print('\n📊 Informações gerais:')
print(df.info())

print('\n📌 Primeiras linhas:')
print(df.head())

print('\n📈 Estatísticas descritivas:')
print(df.describe())

# =========================================================
# DADOS AUSENTES
# =========================================================

print('\n🔍 Valores nulos:')
print(df.isnull().sum())

# =========================================================
# CORRELAÇÃO ENTRE EMPLACAMENTOS E MORTES
# =========================================================

print('\n🧠 Calculando correlação...')

pearson_corr, pearson_p = pearsonr(
    df['EMPLACAMENTOS'],
    df['MORTES']
)

spearman_corr, spearman_p = spearmanr(
    df['EMPLACAMENTOS'],
    df['MORTES']
)

print(f'Correlação de Pearson: {pearson_corr:.4f}')
print(f'P-valor Pearson: {pearson_p:.6f}')

print(f'Correlação de Spearman: {spearman_corr:.4f}')
print(f'P-valor Spearman: {spearman_p:.6f}')

# =========================================================
# GRÁFICO DE DISPERSÃO
# =========================================================

plt.figure(figsize=(10,6))

sns.regplot(
    data=df,
    x='EMPLACAMENTOS',
    y='MORTES',
    scatter_kws={'s':60},
    line_kws={'linewidth':2}
)

plt.title('Relação entre Emplacamentos e Mortes')
plt.xlabel('Emplacamentos')
plt.ylabel('Mortes')
plt.show()

# =========================================================
# EVOLUÇÃO TEMPORAL
# =========================================================

fig, ax1 = plt.subplots(figsize=(16,6))

ax1.plot(df['DATA'], df['EMPLACAMENTOS'], linewidth=2, color='yellow', label='Emplacamentos')
ax1.set_ylabel('Emplacamentos')

ax2 = ax1.twinx()
ax2.plot(df['DATA'], df['MORTES'], linewidth=2, label='Mortes')
ax2.set_ylabel('Mortes')

ax1.set_xlabel('Data')

linha1 = ax1.get_lines()
linha2 = ax2.get_lines()
linhas = linha1 + linha2
labels = [l.get_label() for l in linhas]

ax1.legend(linhas, labels, loc='upper left')

plt.title('Evolução Temporal')
plt.show()

# =========================================================
# MÉDIA MÓVEL
# =========================================================

print('\n📉 Calculando médias móveis...')

# Média móvel de 12 meses

df['MM_EMPLACAMENTOS'] = df['EMPLACAMENTOS'].rolling(12).mean()
df['MM_MORTES'] = df['MORTES'].rolling(12).mean()

plt.figure(figsize=(16,6))

plt.plot(df['DATA'], df['EMPLACAMENTOS'], alpha=0.4)
plt.plot(df['DATA'], df['MM_EMPLACAMENTOS'], linewidth=3)

plt.title('Média Móvel — Emplacamentos')
plt.show()

plt.figure(figsize=(16,6))

plt.plot(df['DATA'], df['MORTES'], alpha=0.4)
plt.plot(df['DATA'], df['MM_MORTES'], linewidth=3)

plt.title('Média Móvel — Mortes')
plt.show()

# =========================================================
# VARIAÇÃO PERCENTUAL
# =========================================================

print('\n📊 Calculando crescimento percentual...')

# Crescimento mensal

df['CRESCIMENTO_EMPLAC'] = df['EMPLACAMENTOS'].pct_change() * 100
df['CRESCIMENTO_MORTES'] = df['MORTES'].pct_change() * 100

print(df[[
    'DATA',
    'CRESCIMENTO_EMPLAC',
    'CRESCIMENTO_MORTES'
]].tail())

# =========================================================
# ANÁLISE ANUAL
# =========================================================

print('\n📅 Análise anual...')

anual = df.groupby('ANO').agg({
    'EMPLACAMENTOS':'sum',
    'MORTES':'sum'
}).reset_index()

print(anual)

# =========================================================
# GRÁFICO ANUAL
# =========================================================

fig, ax = plt.subplots(1,2, figsize=(18,6))

sns.barplot(
    data=anual,
    x='ANO',
    y='EMPLACAMENTOS',
    ax=ax[0]
)

ax[0].set_title('Emplacamentos por Ano')

sns.barplot(
    data=anual,
    x='ANO',
    y='MORTES',
    ax=ax[1]
)

ax[1].set_title('Mortes por Ano')

plt.show()

# =========================================================
# SAZONALIDADE
# =========================================================

print('\n🌦️ Analisando sazonalidade...')

mensal = df.groupby('MES').agg({
    'EMPLACAMENTOS':'mean',
    'MORTES':'mean'
}).reset_index()

fig, ax = plt.subplots(1,2, figsize=(18,5))

sns.lineplot(
    data=mensal,
    x='MES',
    y='EMPLACAMENTOS',
    marker='o',
    ax=ax[0]
)

ax[0].set_title('Sazonalidade dos Emplacamentos')

sns.lineplot(
    data=mensal,
    x='MES',
    y='MORTES',
    marker='o',
    ax=ax[1]
)

ax[1].set_title('Sazonalidade das Mortes')

plt.show()

# =========================================================
# HEATMAP DE CORRELAÇÃO
# =========================================================

print('\n🔥 Heatmap de correlação...')

corr = df[[
    'EMPLACAMENTOS',
    'MORTES',
    'CRESCIMENTO_EMPLAC',
    'CRESCIMENTO_MORTES'
]].corr()

plt.figure(figsize=(8,6))

sns.heatmap(
    corr,
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)

plt.title('Mapa de Correlação')
plt.show()

# =========================================================
# REGRESSÃO LINEAR
# =========================================================

print('\n📈 Executando regressão linear...')

X = df[['EMPLACAMENTOS']]
y = df['MORTES']

modelo = LinearRegression()
modelo.fit(X, y)

predicoes = modelo.predict(X)

r2 = r2_score(y, predicoes)

print(f'Coeficiente Angular: {modelo.coef_[0]:.6f}')
print(f'Intercepto: {modelo.intercept_:.4f}')
print(f'R²: {r2:.4f}')

# =========================================================
# GRÁFICO DA REGRESSÃO
# =========================================================

plt.figure(figsize=(10,6))

plt.scatter(df['EMPLACAMENTOS'], y)
plt.plot(df['EMPLACAMENTOS'], predicoes, linewidth=3)

plt.title('Regressão Linear')
plt.xlabel('Emplacamentos')
plt.ylabel('Mortes')
plt.show()

# =========================================================
# DETECÇÃO DE OUTLIERS
# =========================================================

print('\n🚨 Detectando outliers...')

# Z-score

df['Z_MORTES'] = zscore(df['MORTES'])
df['Z_EMPLAC'] = zscore(df['EMPLACAMENTOS'])

outliers = df[
    (abs(df['Z_MORTES']) > 3) |
    (abs(df['Z_EMPLAC']) > 3)
]

print(outliers[[
    'DATA',
    'EMPLACAMENTOS',
    'MORTES'
]])

# =========================================================
# DISTRIBUIÇÃO DOS DADOS
# =========================================================

fig, ax = plt.subplots(1,2, figsize=(16,5))

sns.histplot(df['EMPLACAMENTOS'], kde=True, ax=ax[0])
ax[0].set_title('Distribuição dos Emplacamentos')

sns.histplot(df['MORTES'], kde=True, ax=ax[1])
ax[1].set_title('Distribuição das Mortes')

plt.show()

# =========================================================
# DECOMPOSIÇÃO TEMPORAL
# =========================================================

print('\n🧩 Decomposição temporal...')

serie = df.set_index('DATA')['MORTES']

resultado = seasonal_decompose(
    serie,
    model='additive',
    period=12
)

resultado.plot()
plt.show()

# =========================================================
# ELASTICIDADE
# =========================================================

print('\n⚖️ Calculando elasticidade...')

# Elasticidade aproximada

df['ELASTICIDADE'] = (
    df['CRESCIMENTO_MORTES'] /
    df['CRESCIMENTO_EMPLAC']
)

print(df[['DATA','ELASTICIDADE']].dropna().head())

# =========================================================
# NORMALIZAÇÃO DOS DADOS
# =========================================================

print('\n📏 Normalizando dados...')

scaler = StandardScaler()

normalizado = scaler.fit_transform(
    df[['EMPLACAMENTOS','MORTES']]
)

normalizado = pd.DataFrame(
    normalizado,
    columns=['EMPLACAMENTOS_NORM','MORTES_NORM']
)

plt.figure(figsize=(16,6))

plt.plot(df['DATA'], normalizado['EMPLACAMENTOS_NORM'])
plt.plot(df['DATA'], normalizado['MORTES_NORM'])

plt.title('Comparação Normalizada')
plt.legend(['Emplacamentos','Mortes'])
plt.show()

# =========================================================
# ANÁLISE DE LAG
# =========================================================

print('\n⏳ Análise de atraso temporal (lag)...')

for lag in range(1,13):

    corr_lag = df['EMPLACAMENTOS'].corr(
        df['MORTES'].shift(lag)
    )

    print(f'Lag {lag:02d}: {corr_lag:.4f}')

# =========================================================
# TAXA DE MORTES POR 100 MIL EMPLACAMENTOS
# =========================================================

print('\n☠️ Taxa de mortalidade proporcional...')

# Evitar divisão por zero

df['TAXA_MORTES'] = np.where(
    df['EMPLACAMENTOS'] > 0,
    (df['MORTES'] / df['EMPLACAMENTOS']) * 100000,
    np.nan
)

plt.figure(figsize=(16,6))

plt.plot(df['DATA'], df['TAXA_MORTES'], linewidth=2)

plt.title('Mortes por 100 mil Emplacamentos')
plt.ylabel('Taxa')
plt.show()

# =========================================================
# TOP MESES MAIS CRÍTICOS
# =========================================================

print('\n🚑 Meses com mais mortes...')

print(
    df.sort_values('MORTES', ascending=False)
      [['DATA','MORTES','EMPLACAMENTOS']]
      .head(10)
)

# =========================================================
# TOP MESES COM MAIS EMPLACAMENTOS
# =========================================================

print('\n🏍️ Meses com mais emplacamentos...')

print(
    df.sort_values('EMPLACAMENTOS', ascending=False)
      [['DATA','EMPLACAMENTOS','MORTES']]
      .head(10)
)

# =========================================================
# INSIGHTS AUTOMÁTICOS
# =========================================================

print('\n🤖 GERANDO INSIGHTS AUTOMÁTICOS...')

if pearson_corr > 0.7:
    print('✔ Existe forte correlação positiva entre emplacamentos e mortes.')
elif pearson_corr > 0.3:
    print('✔ Existe correlação moderada entre emplacamentos e mortes.')
else:
    print('✔ A correlação entre emplacamentos e mortes é fraca.')

if r2 > 0.7:
    print('✔ O modelo linear explica boa parte da variação das mortes.')
else:
    print('✔ Outros fatores além dos emplacamentos influenciam significativamente as mortes.')

# Tendência

inicio = df.iloc[0]['MORTES']
fim = df.iloc[-1]['MORTES']

if fim > inicio:
    print('✔ Houve aumento nas mortes ao longo do período analisado.')
else:
    print('✔ Houve redução nas mortes ao longo do período analisado.')

# =========================================================
# EXPORTAÇÃO DOS DADOS TRATADOS
# =========================================================

print('\n💾 Exportando dados tratados...')

df.to_csv('dados_tratados.csv', index=False)

print('Arquivo salvo com sucesso!')

# =========================================================
# FIM
# =========================================================

print('\n✅ ANÁLISE FINALIZADA COM SUCESSO!')
