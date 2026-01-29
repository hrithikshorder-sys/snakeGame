"""
貪食蛇遊戲 + 深度學習 AI
=============================
- UI: 800x600
- 遊戲區域: 5x5 格子
- 完整遊戲功能
- DQN 深度學習自動玩
"""

import pygame
import random
import numpy as np
from collections import deque
import json
import os

# 嘗試導入深度學習庫
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("警告: PyTorch 未安裝，深度學習功能將無法使用")
    print("請執行: pip install torch")

# ==================== 常數設定 ====================
WINDOW_WIDTH = 800
WINDOW_HEIGHT = 600
GRID_SIZE = 5
CELL_SIZE = 80  # 每格大小
GAME_OFFSET_X = (WINDOW_WIDTH - GRID_SIZE * CELL_SIZE) // 2
GAME_OFFSET_Y = 80

# 顏色
BLACK = (20, 20, 30)
WHITE = (255, 255, 255)
GREEN = (80, 200, 120)
DARK_GREEN = (50, 150, 80)
RED = (220, 80, 80)
BLUE = (80, 140, 220)
GRAY = (60, 60, 80)
LIGHT_GRAY = (100, 100, 120)
GOLD = (255, 215, 0)
PURPLE = (150, 100, 200)

# 方向
UP = (0, -1)
DOWN = (0, 1)
LEFT = (-1, 0)
RIGHT = (1, 0)
DIRECTIONS = [UP, DOWN, LEFT, RIGHT]

# ==================== DQN 神經網路 ====================
if TORCH_AVAILABLE:
    class DQN(nn.Module):
        def __init__(self, input_size=11, hidden_size=256, output_size=4):
            super(DQN, self).__init__()
            self.network = nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, output_size)
            )
        
        def forward(self, x):
            return self.network(x)

    class DQNAgent:
        def __init__(self):
            self.gamma = 0.95  # 折扣因子
            self.epsilon = 1.0  # 探索率
            self.epsilon_min = 0.01
            self.epsilon_decay = 0.995
            self.learning_rate = 0.001
            self.memory = deque(maxlen=10000)
            self.batch_size = 64
            self.model = DQN()
            self.target_model = DQN()
            self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
            self.criterion = nn.MSELoss()
            self.update_target_model()
            self.training_step = 0
            self.scores = []
            self.avg_scores = []
        
        def update_target_model(self):
            self.target_model.load_state_dict(self.model.state_dict())
        
        def get_state(self, game):
            """取得遊戲狀態作為神經網路輸入"""
            head = game.snake[0]
            
            # 四個方向的危險檢測
            danger_up = game.is_collision((head[0], head[1] - 1))
            danger_down = game.is_collision((head[0], head[1] + 1))
            danger_left = game.is_collision((head[0] - 1, head[1]))
            danger_right = game.is_collision((head[0] + 1, head[1]))
            
            # 當前移動方向
            dir_up = game.direction == UP
            dir_down = game.direction == DOWN
            dir_left = game.direction == LEFT
            dir_right = game.direction == RIGHT
            
            # 食物相對位置
            food_up = game.food[1] < head[1]
            food_down = game.food[1] > head[1]
            food_left = game.food[0] < head[0]
            food_right = game.food[0] > head[0]
            
            state = np.array([
                danger_up, danger_down, danger_left, danger_right,
                dir_up, dir_down, dir_left, dir_right,
                food_up or food_down,  # 垂直方向有食物
                food_left or food_right,  # 水平方向有食物
                len(game.snake) / (GRID_SIZE * GRID_SIZE)  # 蛇的長度比例
            ], dtype=np.float32)
            
            return state
        
        def remember(self, state, action, reward, next_state, done):
            self.memory.append((state, action, reward, next_state, done))
        
        def act(self, state, training=True):
            if training and random.random() < self.epsilon:
                return random.randint(0, 3)
            
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                q_values = self.model(state_tensor)
                return q_values.argmax().item()
        
        def replay(self):
            if len(self.memory) < self.batch_size:
                return 0
            
            batch = random.sample(self.memory, self.batch_size)
            states, actions, rewards, next_states, dones = zip(*batch)
            
            states = torch.FloatTensor(np.array(states))
            actions = torch.LongTensor(actions)
            rewards = torch.FloatTensor(rewards)
            next_states = torch.FloatTensor(np.array(next_states))
            dones = torch.FloatTensor(dones)
            
            current_q = self.model(states).gather(1, actions.unsqueeze(1))
            next_q = self.target_model(next_states).max(1)[0].detach()
            target_q = rewards + (1 - dones) * self.gamma * next_q
            
            loss = self.criterion(current_q.squeeze(), target_q)
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            self.training_step += 1
            if self.training_step % 100 == 0:
                self.update_target_model()
            
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay
            
            return loss.item()
        
        def save(self, filepath):
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'epsilon': self.epsilon,
                'training_step': self.training_step,
                'scores': self.scores,
                'avg_scores': self.avg_scores
            }, filepath)
        
        def load(self, filepath):
            if os.path.exists(filepath):
                checkpoint = torch.load(filepath)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.target_model.load_state_dict(checkpoint['model_state_dict'])
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                self.epsilon = checkpoint['epsilon']
                self.training_step = checkpoint['training_step']
                self.scores = checkpoint.get('scores', [])
                self.avg_scores = checkpoint.get('avg_scores', [])
                return True
            return False


# ==================== 遊戲類別 ====================
class SnakeGame:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("🐍 貪食蛇 + 深度學習 AI")
        self.clock = pygame.time.Clock()
        self.font_large = pygame.font.Font(None, 48)
        self.font_medium = pygame.font.Font(None, 32)
        self.font_small = pygame.font.Font(None, 24)
        
        # 遊戲狀態
        self.reset()
        self.high_score = 0
        self.game_speed = 5  # FPS
        
        # AI 相關
        self.ai_mode = False
        self.ai_training = False
        self.agent = DQNAgent() if TORCH_AVAILABLE else None
        self.training_games = 0
        self.model_path = "snake_dqn_model.pth"
        
        # 嘗試載入已訓練的模型
        if self.agent and self.agent.load(self.model_path):
            print("已載入訓練模型")
        
        # 按鈕
        self.buttons = self.create_buttons()
    
    def create_buttons(self):
        buttons = {}
        btn_y = WINDOW_HEIGHT - 80
        btn_width = 140
        btn_height = 40
        gap = 20
        start_x = (WINDOW_WIDTH - (btn_width * 4 + gap * 3)) // 2
        
        buttons['restart'] = pygame.Rect(start_x, btn_y, btn_width, btn_height)
        buttons['ai_play'] = pygame.Rect(start_x + btn_width + gap, btn_y, btn_width, btn_height)
        buttons['ai_train'] = pygame.Rect(start_x + (btn_width + gap) * 2, btn_y, btn_width, btn_height)
        buttons['save'] = pygame.Rect(start_x + (btn_width + gap) * 3, btn_y, btn_width, btn_height)
        
        return buttons
    
    def reset(self):
        """重置遊戲"""
        center = GRID_SIZE // 2
        self.snake = [(center, center)]
        self.direction = RIGHT
        self.next_direction = RIGHT
        self.food = self.spawn_food()
        self.score = 0
        self.game_over = False
        self.steps = 0
        self.steps_without_food = 0
    
    def spawn_food(self):
        """生成食物"""
        available = []
        for x in range(GRID_SIZE):
            for y in range(GRID_SIZE):
                if (x, y) not in self.snake:
                    available.append((x, y))
        if available:
            return random.choice(available)
        return None
    
    def is_collision(self, pos):
        """檢查碰撞"""
        x, y = pos
        # 撞牆
        if x < 0 or x >= GRID_SIZE or y < 0 or y >= GRID_SIZE:
            return True
        # 撞自己
        if pos in self.snake[1:]:
            return True
        return False
    
    def move(self):
        """移動蛇"""
        if self.game_over:
            return -10  # 遊戲結束懲罰
        
        self.direction = self.next_direction
        head = self.snake[0]
        new_head = (head[0] + self.direction[0], head[1] + self.direction[1])
        
        self.steps += 1
        self.steps_without_food += 1
        
        # 檢查碰撞
        if self.is_collision(new_head):
            self.game_over = True
            return -10
        
        # 移動
        self.snake.insert(0, new_head)
        
        # 吃到食物
        reward = 0
        if new_head == self.food:
            self.score += 1
            self.steps_without_food = 0
            if self.score > self.high_score:
                self.high_score = self.score
            self.food = self.spawn_food()
            reward = 10
            if self.food is None:  # 贏了
                self.game_over = True
                reward = 100
        else:
            self.snake.pop()
        
        # 防止無限繞圈
        if self.steps_without_food > GRID_SIZE * GRID_SIZE * 2:
            self.game_over = True
            reward = -10
        
        return reward if reward != 0 else 0.1  # 存活小獎勵
    
    def handle_input(self, key):
        """處理輸入"""
        if key == pygame.K_UP and self.direction != DOWN:
            self.next_direction = UP
        elif key == pygame.K_DOWN and self.direction != UP:
            self.next_direction = DOWN
        elif key == pygame.K_LEFT and self.direction != RIGHT:
            self.next_direction = LEFT
        elif key == pygame.K_RIGHT and self.direction != LEFT:
            self.next_direction = RIGHT
    
    def ai_action(self, action_idx):
        """AI 執行動作"""
        actions = [UP, DOWN, LEFT, RIGHT]
        new_dir = actions[action_idx]
        
        # 防止反向移動
        if (new_dir[0] + self.direction[0], new_dir[1] + self.direction[1]) != (0, 0):
            self.next_direction = new_dir
    
    def draw_grid(self):
        """繪製遊戲格子"""
        for x in range(GRID_SIZE):
            for y in range(GRID_SIZE):
                rect = pygame.Rect(
                    GAME_OFFSET_X + x * CELL_SIZE,
                    GAME_OFFSET_Y + y * CELL_SIZE,
                    CELL_SIZE, CELL_SIZE
                )
                pygame.draw.rect(self.screen, GRAY, rect)
                pygame.draw.rect(self.screen, LIGHT_GRAY, rect, 2)
    
    def draw_snake(self):
        """繪製蛇"""
        for i, (x, y) in enumerate(self.snake):
            rect = pygame.Rect(
                GAME_OFFSET_X + x * CELL_SIZE + 4,
                GAME_OFFSET_Y + y * CELL_SIZE + 4,
                CELL_SIZE - 8, CELL_SIZE - 8
            )
            color = GREEN if i == 0 else DARK_GREEN
            pygame.draw.rect(self.screen, color, rect, border_radius=10)
            
            # 蛇頭眼睛
            if i == 0:
                eye_size = 8
                if self.direction == RIGHT:
                    eye1 = (rect.right - 15, rect.top + 12)
                    eye2 = (rect.right - 15, rect.bottom - 20)
                elif self.direction == LEFT:
                    eye1 = (rect.left + 8, rect.top + 12)
                    eye2 = (rect.left + 8, rect.bottom - 20)
                elif self.direction == UP:
                    eye1 = (rect.left + 12, rect.top + 8)
                    eye2 = (rect.right - 20, rect.top + 8)
                else:
                    eye1 = (rect.left + 12, rect.bottom - 15)
                    eye2 = (rect.right - 20, rect.bottom - 15)
                pygame.draw.circle(self.screen, WHITE, eye1, eye_size)
                pygame.draw.circle(self.screen, WHITE, eye2, eye_size)
                pygame.draw.circle(self.screen, BLACK, eye1, eye_size // 2)
                pygame.draw.circle(self.screen, BLACK, eye2, eye_size // 2)
    
    def draw_food(self):
        """繪製食物"""
        if self.food:
            x, y = self.food
            center = (
                GAME_OFFSET_X + x * CELL_SIZE + CELL_SIZE // 2,
                GAME_OFFSET_Y + y * CELL_SIZE + CELL_SIZE // 2
            )
            pygame.draw.circle(self.screen, RED, center, CELL_SIZE // 2 - 8)
            # 光澤
            pygame.draw.circle(self.screen, (255, 150, 150), 
                             (center[0] - 8, center[1] - 8), 6)
    
    def draw_ui(self):
        """繪製 UI"""
        # 標題
        title = self.font_large.render("🐍 貪食蛇", True, WHITE)
        self.screen.blit(title, (WINDOW_WIDTH // 2 - title.get_width() // 2, 20))
        
        # 分數
        score_text = self.font_medium.render(f"分數: {self.score}", True, GOLD)
        high_text = self.font_medium.render(f"最高: {self.high_score}", True, WHITE)
        self.screen.blit(score_text, (20, 20))
        self.screen.blit(high_text, (20, 50))
        
        # AI 狀態
        if self.ai_mode or self.ai_training:
            mode_text = "🤖 AI 訓練中" if self.ai_training else "🤖 AI 遊玩中"
            mode_surface = self.font_medium.render(mode_text, True, PURPLE)
            self.screen.blit(mode_surface, (WINDOW_WIDTH - 180, 20))
            
            if self.agent:
                eps_text = self.font_small.render(f"探索率: {self.agent.epsilon:.3f}", True, WHITE)
                games_text = self.font_small.render(f"訓練局數: {self.training_games}", True, WHITE)
                self.screen.blit(eps_text, (WINDOW_WIDTH - 180, 50))
                self.screen.blit(games_text, (WINDOW_WIDTH - 180, 75))
        
        # 按鈕
        for name, rect in self.buttons.items():
            color = BLUE
            if name == 'ai_train' and self.ai_training:
                color = PURPLE
            elif name == 'ai_play' and self.ai_mode and not self.ai_training:
                color = PURPLE
            
            pygame.draw.rect(self.screen, color, rect, border_radius=8)
            pygame.draw.rect(self.screen, WHITE, rect, 2, border_radius=8)
            
            labels = {
                'restart': '重新開始',
                'ai_play': 'AI 遊玩',
                'ai_train': '深度學習',
                'save': '儲存模型'
            }
            label = self.font_small.render(labels[name], True, WHITE)
            self.screen.blit(label, (rect.centerx - label.get_width() // 2,
                                     rect.centery - label.get_height() // 2))
        
        # 遊戲結束
        if self.game_over and not self.ai_training:
            overlay = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 150))
            self.screen.blit(overlay, (0, 0))
            
            go_text = self.font_large.render("遊戲結束!", True, RED)
            restart_text = self.font_medium.render("按 SPACE 重新開始", True, WHITE)
            self.screen.blit(go_text, (WINDOW_WIDTH // 2 - go_text.get_width() // 2, 
                                       WINDOW_HEIGHT // 2 - 50))
            self.screen.blit(restart_text, (WINDOW_WIDTH // 2 - restart_text.get_width() // 2,
                                            WINDOW_HEIGHT // 2 + 20))
        
        # 操作說明
        if not self.ai_mode and not self.ai_training:
            help_text = self.font_small.render("方向鍵控制移動", True, LIGHT_GRAY)
            self.screen.blit(help_text, (WINDOW_WIDTH // 2 - help_text.get_width() // 2,
                                         GAME_OFFSET_Y + GRID_SIZE * CELL_SIZE + 10))
    
    def draw(self):
        """繪製所有元素"""
        self.screen.fill(BLACK)
        self.draw_grid()
        self.draw_food()
        self.draw_snake()
        self.draw_ui()
        pygame.display.flip()
    
    def handle_button_click(self, pos):
        """處理按鈕點擊"""
        for name, rect in self.buttons.items():
            if rect.collidepoint(pos):
                if name == 'restart':
                    self.reset()
                    self.ai_mode = False
                    self.ai_training = False
                elif name == 'ai_play':
                    if TORCH_AVAILABLE:
                        self.ai_training = False
                        self.ai_mode = not self.ai_mode
                        if self.ai_mode:
                            self.reset()
                            self.game_speed = 8
                        else:
                            self.game_speed = 5
                elif name == 'ai_train':
                    if TORCH_AVAILABLE:
                        self.ai_mode = False
                        self.ai_training = not self.ai_training
                        if self.ai_training:
                            self.reset()
                            self.game_speed = 60  # 快速訓練
                        else:
                            self.game_speed = 5
                elif name == 'save':
                    if self.agent:
                        self.agent.save(self.model_path)
                        print("模型已儲存!")
                return True
        return False
    
    def train_step(self):
        """AI 訓練步驟"""
        if not self.agent:
            return
        
        state = self.agent.get_state(self)
        action = self.agent.act(state, training=True)
        self.ai_action(action)
        reward = self.move()
        next_state = self.agent.get_state(self)
        done = self.game_over
        
        self.agent.remember(state, action, reward, next_state, done)
        self.agent.replay()
        
        if done:
            self.agent.scores.append(self.score)
            if len(self.agent.scores) >= 10:
                avg = sum(self.agent.scores[-10:]) / 10
                self.agent.avg_scores.append(avg)
            self.training_games += 1
            self.reset()
    
    def ai_play_step(self):
        """AI 遊玩步驟"""
        if not self.agent:
            return
        
        state = self.agent.get_state(self)
        action = self.agent.act(state, training=False)
        self.ai_action(action)
        self.move()
        
        if self.game_over:
            self.reset()
    
    def run(self):
        """主遊戲迴圈"""
        running = True
        move_timer = 0
        
        while running:
            dt = self.clock.tick(60)
            move_timer += dt
            
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE and self.game_over:
                        self.reset()
                    elif not self.ai_mode and not self.ai_training:
                        self.handle_input(event.key)
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    self.handle_button_click(event.pos)
            
            # 遊戲更新
            move_interval = 1000 // self.game_speed
            if move_timer >= move_interval:
                move_timer = 0
                
                if self.ai_training:
                    # 訓練模式：快速執行多步
                    for _ in range(5):
                        self.train_step()
                elif self.ai_mode:
                    self.ai_play_step()
                elif not self.game_over:
                    self.move()
            
            self.draw()
        
        # 結束時儲存模型
        if self.agent and self.training_games > 0:
            self.agent.save(self.model_path)
            print(f"訓練結束，共 {self.training_games} 局，模型已儲存")
        
        pygame.quit()


# ==================== 主程式 ====================
if __name__ == "__main__":
    print("=" * 50)
    print("🐍 貪食蛇 + 深度學習 AI")
    print("=" * 50)
    print("操作說明:")
    print("  - 方向鍵: 控制蛇移動")
    print("  - SPACE: 重新開始")
    print("  - ESC: 離開遊戲")
    print("按鈕功能:")
    print("  - 重新開始: 重置遊戲")
    print("  - AI 遊玩: 讓訓練好的 AI 玩")
    print("  - 深度學習: 開始訓練 AI")
    print("  - 儲存模型: 儲存目前的 AI 模型")
    print("=" * 50)
    
    game = SnakeGame()
    game.run()
