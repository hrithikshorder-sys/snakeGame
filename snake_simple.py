"""
Snake Game with AI
==================
- UI: 800x600
- Game Area: 5x5 grid
- Full game features
- Simple AI auto-play
"""

import pygame
import random
from collections import deque

# ==================== Constants ====================
WINDOW_WIDTH = 800
WINDOW_HEIGHT = 600
GRID_SIZE = 5
CELL_SIZE = 80
GAME_OFFSET_X = (WINDOW_WIDTH - GRID_SIZE * CELL_SIZE) // 2
GAME_OFFSET_Y = 100

# Colors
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
ORANGE = (255, 165, 0)

# Directions
UP = (0, -1)
DOWN = (0, 1)
LEFT = (-1, 0)
RIGHT = (1, 0)


def get_chinese_font(size):
    """Get a font that supports Chinese characters"""
    chinese_fonts = [
        "Microsoft JhengHei",  # Windows Traditional Chinese
        "Microsoft YaHei",     # Windows Simplified Chinese
        "SimHei",              # Chinese
        "PMingLiU",            # Traditional Chinese
        "MingLiU",
        "Arial Unicode MS",
        "Noto Sans CJK TC",
        "Noto Sans CJK SC",
    ]
    
    for font_name in chinese_fonts:
        try:
            font = pygame.font.SysFont(font_name, size)
            # Test if font can render Chinese
            test_surface = font.render("測試", True, WHITE)
            if test_surface.get_width() > 10:
                return font
        except:
            continue
    
    # Fallback to default
    return pygame.font.Font(None, size)


class SimpleAI:
    """Simple AI using BFS pathfinding"""
    
    def get_action(self, game):
        """Find the best direction to food"""
        head = game.snake[0]
        food = game.food
        
        if not food:
            return game.direction
        
        # Use BFS to find food
        path = self.bfs(head, food, game)
        
        if path and len(path) > 1:
            next_pos = path[1]
            dx = next_pos[0] - head[0]
            dy = next_pos[1] - head[1]
            return (dx, dy)
        
        # If no path found, try safe direction
        for direction in [UP, DOWN, LEFT, RIGHT]:
            new_pos = (head[0] + direction[0], head[1] + direction[1])
            if not game.is_collision(new_pos):
                if (direction[0] + game.direction[0], direction[1] + game.direction[1]) != (0, 0):
                    return direction
        
        return game.direction
    
    def bfs(self, start, goal, game):
        """Breadth-first search"""
        queue = deque([[start]])
        visited = {start}
        
        while queue:
            path = queue.popleft()
            current = path[-1]
            
            if current == goal:
                return path
            
            for direction in [UP, DOWN, LEFT, RIGHT]:
                new_pos = (current[0] + direction[0], current[1] + direction[1])
                
                if new_pos not in visited and not game.is_collision(new_pos):
                    visited.add(new_pos)
                    queue.append(path + [new_pos])
        
        return None


class SpeedSlider:
    """Speed control slider"""
    
    def __init__(self, x, y, width, height, min_val=1, max_val=20, initial=5):
        self.rect = pygame.Rect(x, y, width, height)
        self.min_val = min_val
        self.max_val = max_val
        self.value = initial
        self.dragging = False
        self.knob_radius = height // 2 + 4
    
    def get_knob_x(self):
        """Get knob x position based on value"""
        ratio = (self.value - self.min_val) / (self.max_val - self.min_val)
        return self.rect.x + int(ratio * self.rect.width)
    
    def handle_event(self, event):
        """Handle mouse events"""
        if event.type == pygame.MOUSEBUTTONDOWN:
            knob_x = self.get_knob_x()
            knob_rect = pygame.Rect(knob_x - self.knob_radius, 
                                   self.rect.centery - self.knob_radius,
                                   self.knob_radius * 2, self.knob_radius * 2)
            if knob_rect.collidepoint(event.pos) or self.rect.collidepoint(event.pos):
                self.dragging = True
                self.update_value(event.pos[0])
        elif event.type == pygame.MOUSEBUTTONUP:
            self.dragging = False
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self.update_value(event.pos[0])
    
    def update_value(self, mouse_x):
        """Update value based on mouse x position"""
        ratio = (mouse_x - self.rect.x) / self.rect.width
        ratio = max(0, min(1, ratio))
        self.value = int(self.min_val + ratio * (self.max_val - self.min_val))
    
    def draw(self, screen, font):
        """Draw the slider"""
        # Track background
        pygame.draw.rect(screen, GRAY, self.rect, border_radius=5)
        
        # Filled portion
        knob_x = self.get_knob_x()
        filled_rect = pygame.Rect(self.rect.x, self.rect.y, 
                                  knob_x - self.rect.x, self.rect.height)
        pygame.draw.rect(screen, BLUE, filled_rect, border_radius=5)
        
        # Border
        pygame.draw.rect(screen, LIGHT_GRAY, self.rect, 2, border_radius=5)
        
        # Knob
        pygame.draw.circle(screen, WHITE, (knob_x, self.rect.centery), self.knob_radius)
        pygame.draw.circle(screen, BLUE, (knob_x, self.rect.centery), self.knob_radius - 3)
        
        # Value text
        value_text = font.render(str(self.value), True, WHITE)
        screen.blit(value_text, (knob_x - value_text.get_width() // 2, 
                                 self.rect.centery - value_text.get_height() // 2))


class SnakeGame:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Snake Game")
        self.clock = pygame.time.Clock()
        
        # Fonts with Chinese support
        self.font_large = get_chinese_font(42)
        self.font_medium = get_chinese_font(28)
        self.font_small = get_chinese_font(22)
        
        # Game state
        self.reset()
        self.high_score = 0
        
        # AI
        self.ai_mode = False
        self.ai = SimpleAI()
        
        # Speed slider
        slider_width = 200
        slider_x = (WINDOW_WIDTH - slider_width) // 2
        self.speed_slider = SpeedSlider(slider_x, WINDOW_HEIGHT - 40, slider_width, 16, 
                                        min_val=1, max_val=100, initial=10)
        
        # Buttons
        self.buttons = self.create_buttons()
    
    def create_buttons(self):
        buttons = {}
        btn_y = WINDOW_HEIGHT - 90
        btn_width = 160
        btn_height = 40
        gap = 40
        start_x = (WINDOW_WIDTH - (btn_width * 2 + gap)) // 2
        
        buttons['restart'] = pygame.Rect(start_x, btn_y, btn_width, btn_height)
        buttons['ai_play'] = pygame.Rect(start_x + btn_width + gap, btn_y, btn_width, btn_height)
        
        return buttons
    
    def reset(self):
        """Reset game"""
        center = GRID_SIZE // 2
        self.snake = [(center, center)]
        self.direction = RIGHT
        self.next_direction = RIGHT
        self.food = self.spawn_food()
        self.score = 0
        self.game_over = False
    
    def spawn_food(self):
        """Spawn food"""
        available = []
        for x in range(GRID_SIZE):
            for y in range(GRID_SIZE):
                if (x, y) not in self.snake:
                    available.append((x, y))
        if available:
            return random.choice(available)
        return None
    
    def is_collision(self, pos):
        """Check collision"""
        x, y = pos
        if x < 0 or x >= GRID_SIZE or y < 0 or y >= GRID_SIZE:
            return True
        if pos in self.snake:
            return True
        return False
    
    def move(self):
        """Move snake"""
        if self.game_over:
            return
        
        self.direction = self.next_direction
        head = self.snake[0]
        new_head = (head[0] + self.direction[0], head[1] + self.direction[1])
        
        # Check collision
        if self.is_collision(new_head):
            self.game_over = True
            return
        
        # Move
        self.snake.insert(0, new_head)
        
        # Eat food
        if new_head == self.food:
            self.score += 1
            if self.score > self.high_score:
                self.high_score = self.score
            self.food = self.spawn_food()
            if self.food is None:
                self.game_over = True  # Win!
        else:
            self.snake.pop()
    
    def handle_input(self, key):
        """Handle input"""
        if key == pygame.K_UP and self.direction != DOWN:
            self.next_direction = UP
        elif key == pygame.K_DOWN and self.direction != UP:
            self.next_direction = DOWN
        elif key == pygame.K_LEFT and self.direction != RIGHT:
            self.next_direction = LEFT
        elif key == pygame.K_RIGHT and self.direction != LEFT:
            self.next_direction = RIGHT
    
    def draw_grid(self):
        """Draw game grid"""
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
        """Draw snake"""
        for i, (x, y) in enumerate(self.snake):
            rect = pygame.Rect(
                GAME_OFFSET_X + x * CELL_SIZE + 4,
                GAME_OFFSET_Y + y * CELL_SIZE + 4,
                CELL_SIZE - 8, CELL_SIZE - 8
            )
            color = GREEN if i == 0 else DARK_GREEN
            pygame.draw.rect(self.screen, color, rect, border_radius=10)
            
            # Snake head eyes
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
        """Draw food"""
        if self.food:
            x, y = self.food
            center = (
                GAME_OFFSET_X + x * CELL_SIZE + CELL_SIZE // 2,
                GAME_OFFSET_Y + y * CELL_SIZE + CELL_SIZE // 2
            )
            pygame.draw.circle(self.screen, RED, center, CELL_SIZE // 2 - 8)
            pygame.draw.circle(self.screen, (255, 150, 150), 
                             (center[0] - 8, center[1] - 8), 6)
    
    def draw_ui(self):
        """Draw UI"""
        # Title
        title = self.font_large.render("貪食蛇遊戲", True, WHITE)
        self.screen.blit(title, (WINDOW_WIDTH // 2 - title.get_width() // 2, 15))
        
        # Score
        score_text = self.font_medium.render(f"分數: {self.score}", True, GOLD)
        high_text = self.font_medium.render(f"最高: {self.high_score}", True, WHITE)
        self.screen.blit(score_text, (20, 20))
        self.screen.blit(high_text, (20, 55))
        
        # AI status
        if self.ai_mode:
            mode_surface = self.font_medium.render("AI 遊玩中", True, PURPLE)
            self.screen.blit(mode_surface, (WINDOW_WIDTH - mode_surface.get_width() - 20, 20))
        
        # Speed label
        speed_label = self.font_small.render("速度控制:", True, LIGHT_GRAY)
        self.screen.blit(speed_label, (self.speed_slider.rect.x - speed_label.get_width() - 15, 
                                       WINDOW_HEIGHT - 48))
        
        # Speed value on right
        speed_val = self.font_small.render(f"{self.speed_slider.value}", True, ORANGE)
        self.screen.blit(speed_val, (self.speed_slider.rect.right + 15, WINDOW_HEIGHT - 48))
        
        # Speed slider
        self.speed_slider.draw(self.screen, self.font_small)
        
        # Buttons
        for name, rect in self.buttons.items():
            color = PURPLE if (name == 'ai_play' and self.ai_mode) else BLUE
            
            pygame.draw.rect(self.screen, color, rect, border_radius=10)
            pygame.draw.rect(self.screen, WHITE, rect, 2, border_radius=10)
            
            if name == 'restart':
                label = self.font_small.render("重新開始", True, WHITE)
            else:
                label = self.font_small.render("AI 遊玩" if not self.ai_mode else "手動玩", True, WHITE)
            
            self.screen.blit(label, (rect.centerx - label.get_width() // 2,
                                     rect.centery - label.get_height() // 2))
        
        # Game over overlay
        if self.game_over:
            overlay = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 180))
            self.screen.blit(overlay, (0, 0))
            
            if self.food is None:
                go_text = self.font_large.render("恭喜通關!", True, GOLD)
            else:
                go_text = self.font_large.render("遊戲結束!", True, RED)
            
            final_score = self.font_medium.render(f"最終分數: {self.score}", True, WHITE)
            restart_text = self.font_medium.render("按 SPACE 重新開始", True, LIGHT_GRAY)
            
            self.screen.blit(go_text, (WINDOW_WIDTH // 2 - go_text.get_width() // 2, 
                                       WINDOW_HEIGHT // 2 - 80))
            self.screen.blit(final_score, (WINDOW_WIDTH // 2 - final_score.get_width() // 2,
                                           WINDOW_HEIGHT // 2 - 20))
            self.screen.blit(restart_text, (WINDOW_WIDTH // 2 - restart_text.get_width() // 2,
                                            WINDOW_HEIGHT // 2 + 40))
        
        # Help text
        if not self.ai_mode and not self.game_over:
            help_text = self.font_small.render("方向鍵控制移動", True, LIGHT_GRAY)
            self.screen.blit(help_text, (WINDOW_WIDTH // 2 - help_text.get_width() // 2,
                                         GAME_OFFSET_Y + GRID_SIZE * CELL_SIZE + 10))
    
    def draw(self):
        """Draw all elements"""
        self.screen.fill(BLACK)
        self.draw_grid()
        self.draw_food()
        self.draw_snake()
        self.draw_ui()
        pygame.display.flip()
    
    def handle_button_click(self, pos):
        """Handle button click"""
        for name, rect in self.buttons.items():
            if rect.collidepoint(pos):
                if name == 'restart':
                    self.reset()
                    self.ai_mode = False
                elif name == 'ai_play':
                    self.ai_mode = not self.ai_mode
                    if self.ai_mode:
                        self.reset()
                return True
        return False
    
    def run(self):
        """Main game loop"""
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
                    elif event.key == pygame.K_SPACE:
                        if self.game_over:
                            self.reset()
                    elif not self.ai_mode:
                        self.handle_input(event.key)
                elif event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP, pygame.MOUSEMOTION):
                    self.speed_slider.handle_event(event)
                    if event.type == pygame.MOUSEBUTTONDOWN:
                        self.handle_button_click(event.pos)
            
            # Game update
            game_speed = self.speed_slider.value
            move_interval = 1000 // max(1, game_speed)
            if move_timer >= move_interval:
                move_timer = 0
                
                if self.ai_mode and not self.game_over:
                    # AI move
                    new_dir = self.ai.get_action(self)
                    if (new_dir[0] + self.direction[0], new_dir[1] + self.direction[1]) != (0, 0):
                        self.next_direction = new_dir
                    self.move()
                    if self.game_over:
                        self.reset()  # AI mode auto restart
                elif not self.game_over:
                    self.move()
            
            self.draw()
        
        pygame.quit()


if __name__ == "__main__":
    game = SnakeGame()
    game.run()
