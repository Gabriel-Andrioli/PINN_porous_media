# Estratégia — Multi-Window Time-Marching PIANN + Destilação Simbólica

Este documento descreve o funcionamento completo da **Estratégia** implementada para resolver a equação unidimensional de **Buckley–Leverett** (drenagem água–CO₂ em meio poroso) e obter uma solução simbólica fechada para a saturação $S(x, t)$.

---

## 1. Visão Geral do Pipeline

A estratégia é composta por três estágios sequenciais:

1. **Solucionador Neural por Janelas Temporais (`MultiWindowPIANN`)**: particiona o tempo normalizado $t \in [0, 1]$ em 5 subintervalos sequenciais e treina uma rede `PIANN` em cada janela com resíduo conservativo upwind Crank–Nicolson.
2. **Destilação Simbólica (`PySR`)**: amostra a superfície espaço-temporal gerada pela rede treinada em uma grade uniforme e busca uma expressão matemática fechada $S(x, t)$ por regressão simbólica evolutiva.
3. **Normalização Simbólica da Largura do Choque**: decompõe automaticamente a expressão simbólica descoberta, ancora a posição da frente via conservação global de massa da EDP e congela a largura horizontal da rampa do choque no tamanho observado na segunda discretização temporal.

---

## 2. Arquitetura (`MultiWindowPIANN`)

Definida em `pinn_buckley_leverett/models.py`:

- **Particionamento temporal**: o domínio $t \in [0, 1]$ é dividido em **5 janelas desacopladas**:
  $$[0.00,\; 0.12], \quad [0.12,\; 0.25], \quad [0.25,\; 0.45], \quad [0.45,\; 0.70], \quad [0.70,\; 1.00]$$
- **Bloco base por janela (`PIANN`)**: cada janela possui uma rede sequência-para-sequência (*Encoder–Decoder GRU* com atenção de Bahdanau, `hidden_dim = 48`) operando sobre uma grade espacial de `n_spatial = 81` pontos em $x \in [0, 1]$.
- **Restrições exatas (*hard constraints*)**:
  - **Contorno de entrada**: $S(0, t) = S_E$ imposto diretamente no início da sequência decodificadora.
  - **Limitação física**: a saída passa por ativação `sigmoid`, garantindo $S(x, t) \in (0, 1)$.
  - **Encadeamento entre janelas (`forward_with_ic`)**: em cada janela $k$, o tempo local normalizado é $\tau = \frac{t - t_k}{t_{k+1} - t_k} \in [0, 1]$. Para $\tau = 0$, o perfil espacial da janela $k$ é travado exatamente no perfil final congelado da janela anterior $k - 1$ (e na condição inicial $S(x > 0, 0) = 1$, $S(0, 0) = S_E$ para $k = 0$).

---

## 3. Formulação Conservativa e Função de Perda (Upwind Crank–Nicolson)

Definida em `pinn_buckley_leverett/losses.py`:

A lei de conservação é discretizada diretamente sobre a grade $(t_n, x_i)$ de cada janela ($n = 0, \dots, 50$; $i = 0, \dots, 80$), sem diferenciação automática de segunda ordem e sem viscosidade artificial:

$$\frac{\partial S}{\partial t} + \frac{\partial f_w(S)}{\partial x} = 0$$

- **Fluxo espacial upwind**: como $\frac{df_w}{dS} \ge 0$ para $S \in [0, 1]$, as características se propagam estritamente da esquerda para a direita. A derivada espacial utiliza diferença atrasada conservativa entre células adjacentes:
  $$\frac{f^{\text{CN}}_i - f^{\text{CN}}_{i-1}}{\Delta x}$$
- **Média temporal híbrida (`compute_crank_nicolson_flux`)**:
  - **Primeiro passo temporal ($n = 0 \to 1$, em $\tau = \Delta\tau$)**: usa Euler implícito puro ($f^{\text{CN}} = f_w(S^1)$) para evitar oscilações numéricas (*ringing*) provocadas pela descontinuidade inicial em $x = 0$.
  - **Passos subsequentes ($n \ge 1$)**: usa a média temporal de **Crank–Nicolson** ($2^{\text{a}}$ ordem no tempo), reduzindo a difusão numérica e mantendo a conservação de massa:
    $$f^{\text{CN}}_i = \frac{f_w(S^{n+1}_i) + f_w(S^n_i)}{2}$$
- **Função de perda da janela**: erro quadrático médio (MSE) do mapa de resíduos 2D resultante:
  $$\mathcal{L}_{\text{janela}} = \operatorname{MSE}\!\left(\frac{S^{n+1}_i - S^n_i}{\Delta t} + \frac{f^{\text{CN}}_i - f^{\text{CN}}_{i-1}}{\Delta x}\right)$$

---

## 4. Treinamento Sequencial (*Time-Marching*)

Definido em `pinn_buckley_leverett/config.py` (`TimeMarchingConfig`) e `pinn_buckley_leverett/trainers.py` (`train_piann_time_marching`):

- **Causalidade temporal**: as 5 janelas são treinadas em ordem cronológica estrita, com `51` passos de tempo por janela (resultando em passos $\Delta t$ entre `0.0024` nas janelas iniciais pré-*breakthrough* e `0.0060` na última janela).
- **Orçamento de épocas por janela**: `(600, 450, 400, 250, 250)` épocas com otimizador Adam, agendador `CosineAnnealingLR` (`lr_min = 1e-4`) e *gradient clipping* (`grad_clip_norm = 1.0`).
- **Warm-start**: a primeira janela inicia com `lr_initial = 3e-3`; cada janela seguinte ($k \ge 1$) herda os pesos treinados da janela $k - 1$ e otimiza com `lr_warmstart = 2e-3`.
- **Early stopping**: após atingir `early_stop_min_epochs = 150`, o treino da janela é encerrado antecipadamente se $\mathcal{L}_{\text{janela}} < 5 \times 10^{-4}$, preservando o estado em memória e congelando seu perfil final como condição inicial da próxima janela.

---

## 5. Destilação Simbólica (`PySR`)

Definida em `pinn_buckley_leverett/symbolic.py` (`fit_symbolic_regression`) e configurada em `run_strategy.py`:

- **Amostragem uniforme**: após o treinamento, o modelo `MultiWindowPIANN` completo é avaliado em uma grade uniforme de `65 × 65` pontos (`4225` amostras) sobre $[0, 1]^2$, sem ponderação por gradiente para evitar distorção na singularidade da rarefação em $x = 0$.
- **Busca evolutiva (`PySRRegressor`)**:
  - `niterations = 300`, `populations = 36`, `maxsize = 32`, `parsimony = 1e-4`.
  - `model_selection = "accuracy"` (prioriza menor erro na superfície destilada).
  - Operadores binários: `+`, `*`, `-`, `/`, `min`.
  - Operadores unários: `exp`, `tanh`, `sqrt`, `inv(x) = 1/x`, `relu`, `heaviside`.
  - Restrições de aninhamento para impedir composições degeneradas (`relu`, `heaviside`, `exp`, `tanh`, `sqrt`).

---

## 6. Normalização Simbólica da Largura do Choque

Definida em `pinn_buckley_leverett/symbolic.py` (`normalize_symbolic_shock_width`):

Na equação simbólica obtida diretamente pelo PySR, a interação entre o operador $\min$ interno e o teto de saturação gera uma rampa de choque cuja largura horizontal cresce linearmente com o tempo ($W(t) \propto t$). Para eliminar esse alargamento progressivo usando **apenas a própria expressão simbólica e a física da EDP**:

1. **Separação estrutural via SymPy**: a função identifica automaticamente o platô superior $S_{\max}$, o ramo analítico de rarefação $S_{\text{raref}}(x, t)$ e o ramo de choque $S_{\text{shock}}(x, t)$, determinando as fronteiras assintóticas $\xi_{\text{início}}$ e $\xi_{\text{fim}}$.
2. **Âncora física pelo balanço global de massa**: usando apenas o ramo simbólico de rarefação $S_{\text{raref}}$ e a curva de fluxo fracionário $f_w(S)$, resolve-se:
   $$\int_0^{\xi_0} \big(1 - S_{\text{raref}}(\xi)\big)\,d\xi = f_w(1) - f_w(0)$$
   obtendo a velocidade autossimilar da frente $\xi_0 \approx 3.4761$.
3. **Congelamento da largura na $2^{\text{a}}$ discretização temporal ($t_{\text{ref}} = t_1 \approx 0.0169$)**:
   Para todo $t > t_{\text{ref}}$, apenas o ramo de choque tem sua coordenada espacial reescalada em torno de $\xi_0\,t$ pelo fator de razão de larguras $\gamma(t) = \frac{W(t)}{W(t_{\text{ref}})} = \frac{t}{t_{\text{ref}}}$:
   $$x_{\text{eff}}(x, t) = \xi_0\,t + \max\!\left(1,\, \frac{t}{t_{\text{ref}}}\right)\big(x - \xi_0\,t\big)$$
   $$S_{\text{norm}}(x, t) = \min\!\Big(S_{\max},\; \max\!\big(S_{\text{raref}}(x, t),\; S_{\text{shock}}(x_{\text{eff}}, t)\big)\Big)$$
   Dessa forma, o ramo de rarefação permanece intacto enquanto a largura horizontal do choque fica fixada em $W_{\text{ref}} \approx 0.0297$ ao longo de todo o regime pré-*breakthrough*.

---

## 7. Como Executar e Arquivos Principais

Para executar todo o fluxo da estratégia (treinamento multi-window, PySR, normalização e exportação de métricas e gráficos):

```bash
python run_strategy.py --sr-iterations 300
```

Arquivos diretamente relacionados:

- `pinn_buckley_leverett/config.py`: hiperparâmetros em `TimeMarchingConfig` e `SymbolicConfig`.
- `pinn_buckley_leverett/models.py`: `PIANN.forward_with_ic` e `MultiWindowPIANN`.
- `pinn_buckley_leverett/losses.py`: `compute_crank_nicolson_flux` e `compute_piann_cn_residual_map`.
- `pinn_buckley_leverett/trainers.py`: `train_piann_time_marching`.
- `pinn_buckley_leverett/symbolic.py`: `fit_symbolic_regression` e `normalize_symbolic_shock_width`.
- `run_strategy.py`: script CLI de execução e exportação para `outputs/strategy_metrics.json` e gráficos.
- `notebooks/figures.ipynb`: visualização das equações simbólicas, curvas de convergência por janela e animações interativas.
