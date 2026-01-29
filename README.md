# 🐍 貪食蛇 + DQN 深度強化學習 (Snake AI)

這是一個結合經典貪食蛇遊戲與 **Deep Q-Network (DQN)** 深度強化學習演算法的專案。透過 PyTorch 實作神經網路，讓 AI 代理人 (Agent) 能夠自主學習如何玩貪食蛇，並隨著訓練次數增加而變得更聰明。

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![Pygame](https://img.shields.io/badge/Pygame-2.5%2B-green)

## ✨ 特色 (Features)

*   **經典遊戲體驗**：完整實作貪食蛇遊戲邏輯，包含流暢的動畫與碰撞檢測。
*   **多種模式**：
    *   🎮 **玩家模式**：使用鍵盤方向鍵手動遊玩。
    *   🤖 **AI 遊玩模式**：觀看訓練好的 AI 模型展示成果。
    *   🧠 **深度學習模式**：即時訓練 AI，視覺化觀察 AI 的學習過程（加速版）。
*   **圖形化介面 (GUI)**：整合 Pygame 介面，提供直觀的按鈕控制（開始、切換模式、儲存模型）。
*   **模型持久化**：支援儲存與載入訓練好的模型 (`.pth` 檔)，訓練成果不丟失。
*   **狀態視覺化**：即時顯示分數、最高分、Epsilon 值（探索率）與訓練局數。

## 🛠️ 技術棧 (Tech Stack)

*   **語言**: Python 3
*   **遊戲引擎**: Pygame
*   **深度學習框架**: PyTorch
*   **數值運算**: NumPy

## 📦 安裝說明 (Installation)

1.  **複製專案 (Clone)**
    ```bash
    git clone https://github.com/your-username/snake-ai.git
    cd snake-ai
    ```

2.  **建立虛擬環境 (可選但推薦)**
    ```bash
    python -m venv venv
    # Windows
    venv\Scripts\activate
    # macOS/Linux
    source venv/bin/activate
    ```

3.  **安裝依賴套件**
    ```bash
    pip install -r requirements.txt
    ```
    *若無 GPU 支援，PyTorch 預設會安裝 CPU 版本，仍可正常執行本專案。*

## 🚀 使用說明 (Usage)

執行主程式啟動遊戲：

```bash
python snake_dqn.py
```

### 介面操作
遊戲視窗下方設有四個功能按鈕：

1.  **重新開始 (Restart)**: 重置當前遊戲局。
2.  **AI 遊玩 (AI Play)**: 載入已訓練的模型，讓 AI 自動遊玩（正常速度）。
3.  **深度學習 (AI Train)**: 開始/暫停訓練模式。此模式下遊戲速度會大幅加快，以便快速累積經驗。
4.  **儲存模型 (Save Model)**: 手動將當前的神經網路權重儲存至 `snake_dqn_model.pth`。

### 鍵盤控制 (玩家模式)
*   ⬆️ `Up` / ⬇️ `Down` / ⬅️ `Left` / ➡️ `Right`: 控制蛇的移動方向。
*   `SPACE`: 遊戲結束時重新開始。
*   `ESC`: 離開遊戲。

## 🧠 核心演算法 (Core Algorithm)

本專案使用 **DQN (Deep Q-Network)** 演算法，這是結合 Q-Learning 與深度神經網路的技術。

### 1. 狀態表示 (State Representation)
AI 看到的不是像素畫面，而是一組由 **11 個特徵** 組成的向量：
*   **危險偵測** (4): 蛇頭上方、下方、左方、右方是否有障礙物（牆壁或身體）。
*   **移動方向** (4): 當前蛇的移動方向（上、下、左、右 One-hot 編碼）。
*   **食物位置** (2): 食物相對於蛇頭的垂直與水平方向（例如：食物在左邊、食物在上方）。
*   **蛇身比例** (1): 蛇身長度佔地圖總格數的比例（正規化）。

### 2. 神經網路架構 (Neural Network)
*   **Input Layer**: 11 個神經元（對應上述狀態）。
*   **Hidden Layers**: 兩層全連接層 (Linear)，每層 256 個神經元，搭配 ReLU 激活函數。
*   **Output Layer**: 4 個神經元，代表四個動作（上、下、左、右）的 Q 值。

### 3. 獎勵機制 (Reward System)
*   **吃到食物**: +10 分
*   **撞牆/撞自己**: -10 分
*   **存活每一步**: +0.1 分（鼓勵存活）
*   **無限繞圈懲罰**: 若過久未吃到食物，視為遊戲結束並給予懲罰。

## 📂 專案結構 (Project Structure)

```
snake-ai/
├── snake_dqn.py        # 主程式 (包含遊戲邏輯與 DQN 實作)
├── snake_simple.py     # 簡易版貪食蛇 (無 AI，純規則測試用)
├── requirements.txt    # 依賴套件列表
├── README.md           # 專案說明文件
└── SPEC.md             # 詳細技術規格書
```

## 🤝 貢獻 (Contributing)

歡迎提交 Pull Requests 或 Issues 來改進這個專案！目前的改進方向包括：
*   新增 CNN 版本（直接輸入遊戲畫面像素）。
*   優化獎勵函數以加快收斂速度。
*   增加雙人對戰模式（AI vs Human）。

## 📄 授權 (License)

MIT License
