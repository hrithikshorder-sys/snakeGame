# Snake AI Technical Specification (SPEC)

## 1. 系統概觀 (System Overview)

本系統為一個整合深度強化學習 (Deep Reinforcement Learning) 的貪食蛇遊戲應用程式。系統主要由兩個模組構成：**遊戲環境 (Environment)** 與 **學習代理人 (Agent)**。

*   **環境 (Environment)**: 負責遊戲邏輯、畫面渲染、物理碰撞檢測以及提供當前狀態 (State) 與獎勵 (Reward) 給代理人。
*   **代理人 (Agent)**: 基於 Deep Q-Network (DQN) 演算法，根據環境提供的狀態決策最佳行動 (Action)，並透過經驗回放 (Experience Replay) 進行自我訓練。

## 2. 環境規格 (Environment Specification)

### 2.1 遊戲參數
*   **視窗解析度**: 800 x 600 px
*   **網格尺寸 (Grid Size)**: 5 x 5 (為了加速訓練收斂，預設較小)
*   **單格像素 (Cell Size)**: 80 px
*   **刷新率 (FPS)**:
    *   玩家/普通 AI 模式: 5~8 FPS
    *   訓練模式: 60+ FPS (最大化運算速度)

### 2.2 狀態空間 (State Space)
代理人接收的輸入是一個維度為 `11` 的向量，由 `DQNAgent.get_state()` 函數生成：

| 索引 | 描述 | 類型 | 範例值 |
| :--- | :--- | :--- | :--- |
| 0 | 上方是否有危險 (撞牆/撞身) | Boolean (0/1) | 0 |
| 1 | 下方是否有危險 | Boolean (0/1) | 1 |
| 2 | 左方是否有危險 | Boolean (0/1) | 0 |
| 3 | 右方是否有危險 | Boolean (0/1) | 0 |
| 4 | 當前方向是否為上 | Boolean (0/1) | 0 |
| 5 | 當前方向是否為下 | Boolean (0/1) | 0 |
| 6 | 當前方向是否為左 | Boolean (0/1) | 0 |
| 7 | 當前方向是否為右 | Boolean (0/1) | 1 |
| 8 | 食物是否在垂直方向 (上/下) | Boolean (0/1) | 1 |
| 9 | 食物是否在水平方向 (左/右) | Boolean (0/1) | 0 |
| 10 | 蛇身長度比例 (Normalized) | Float [0, 1] | 0.12 |

### 2.3 動作空間 (Action Space)
輸出層大小為 `4`，對應四個離散動作：
*   `0`: 向上 (UP)
*   `1`: 向下 (DOWN)
*   `2`: 向左 (LEFT)
*   `3`: 向右 (RIGHT)
*   *限制條件*: AI 會過濾掉與當前前進方向完全相反的無效動作 (例如當前向右時不能直接向左)。

### 2.4 獎勵函數 (Reward Function)
為了引導 AI 學習，定義如下回饋機制：
*   **R_eat (+10)**: 當蛇頭座標等於食物座標。
*   **R_die (-10)**: 當發生碰撞 (牆壁或身體)。
*   **R_win (+100)**: 當蛇身長度填滿地圖。
*   **R_loop (-10)**: 當連續步數超過 `GRID_SIZE^2 * 2` 仍未吃到食物 (防止死循環)。
*   **R_step (+0.1)**: 每存活一步給予微小獎勵。

## 3. 代理人規格 (Agent Specification)

### 3.1 神經網路架構 (Network Architecture)
使用 PyTorch `torch.nn` 模組構建：

*   **模型類別**: Feedforward Neural Network (FNN)
*   **層級結構**:
    1.  **Input Layer**: 11 nodes (State input)
    2.  **Hidden Layer 1**: 256 nodes, Activation: ReLU
    3.  **Hidden Layer 2**: 256 nodes, Activation: ReLU
    4.  **Output Layer**: 4 nodes (Q-values for actions)
*   **優化器 (Optimizer)**: Adam
    *   Learning Rate: 0.001
*   **損失函數 (Loss Function)**: MSELoss (Mean Squared Error)

### 3.2 訓練超參數 (Hyperparameters)
*   **Gamma (折扣因子)**: 0.95 (重視長期收益)
*   **Epsilon (探索率)**: 初始值 1.0，最小值 0.01，衰減率 0.995
    *   採用 Epsilon-Greedy 策略平衡探索 (Exploration) 與利用 (Exploitation)。
*   **Batch Size**: 64 (每次從記憶體抽樣的樣本數)
*   **Memory Size**: 10,000 (Replay Buffer 最大容量)
*   **Target Network Update**: 每 100 步同步一次主網路權重至目標網路。

### 3.3 經驗回放 (Experience Replay)
*   使用 `collections.deque` 儲存經驗元組 `(state, action, reward, next_state, done)`。
*   訓練時隨機抽樣 `Batch Size` 筆資料進行訓練，打破資料相關性，提升訓練穩定度。

## 4. 軟體架構與流程

### 4.1 檔案結構
*   `snake_dqn.py`: 單一入口文件，包含 `DQN`, `DQNAgent`, `SnakeGame` 三個主要 Class。

### 4.2 核心類別描述
*   **Class DQN(nn.Module)**:
    *   定義神經網路結構。
    *   `forward(x)`: 前向傳播計算 Q 值。

*   **Class DQNAgent**:
    *   管理兩個網路: `model` (主要訓練) 與 `target_model` (計算目標 Q 值)。
    *   `act(state)`: 根據 Epsilon 決定隨機或預測動作。
    *   `remember(...)`: 存入經驗到記憶體。
    *   `replay()`: 執行隨機抽樣並進行反向傳播 (Backpropagation) 更新權重。

*   **Class SnakeGame**:
    *   初始化 Pygame 視窗與資源。
    *   `run()`: 遊戲主迴圈，負責事件監聽與畫面繪製。
    *   `train_step()`: 訓練模式下的單步邏輯 (獲取狀態 -> 動作 -> 獲得獎勵 -> 訓練)。
    *   `ai_play_step()`: 推論模式下的單步邏輯 (僅前向傳播，不更新權重)。

## 5. 數據流圖 (Data Flow)

1.  **Input**: 遊戲畫面 -> 提取特徵 -> State Vector (1x11)
2.  **Decision**: State -> DQN Model -> Q-Values -> Argmax -> Action
3.  **Execution**: Action -> Game Engine -> Update Snake Position
4.  **Feedback**: Game Engine -> Calculate Reward & Check Collision -> Next State
5.  **Storage**: (State, Action, Reward, Next State, Done) -> Replay Memory
6.  **Learning**: Replay Memory -> Random Batch -> Loss Calculation -> Backpropagation -> Update Weights

## 6. 未來擴充規劃
*   **CNN 輸入**: 改用卷積神經網路處理原始像素輸入，而非人工特徵。
*   **Dueling DQN**: 分離狀態價值與動作優勢值，提升學習效率。
*   **模型熱加載**: 允許在不重啟遊戲的情況下切換不同的模型權重檔。
