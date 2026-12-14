import numpy as np

class Physics:
    def __init__(self, ball_pos, ball_vel, left_paddle_pos, right_paddle_pos, paddle_speed=6.0, paddle_height=1.5, dt=0.016,
                 max_angle=np.radians(60), speed_up=1.05, max_speed=3.0):
        self.pos = ball_pos
        self.vel = ball_vel
        self.left_paddle = left_paddle_pos
        self.right_paddle = right_paddle_pos
        self.paddle_speed = paddle_speed
        self.paddle_height = paddle_height
        self.dt = dt
        self.max_angle = max_angle
        self.speed_up = speed_up
        self.max_speed = max_speed

    def move_paddle(self, paddle, direction, dt):
        paddle = self.left_paddle if paddle == "left" else self.right_paddle
        paddle[1] = np.clip(paddle[1] + direction * self.paddle_speed * dt, 0, 10 - self.paddle_height)

    def move_paddle_action(self, action, dt):
        if action != 0:
            paddle = self.left_paddle if action in (1, 2) else self.right_paddle
            direction = 1 if action in (1, 3) else -1
            paddle[1] = np.clip(paddle[1] + direction * self.paddle_speed * dt, 0, 10 - self.paddle_height)

    def bounce(self, paddle, direction):
        centre = paddle[1] + self.paddle_height / 2
        r = np.clip((self.pos[1] - centre) / (self.paddle_height / 2), -1, 1)
        angle = r * self.max_angle
        speed = min(np.linalg.norm(self.vel) * self.speed_up, self.max_speed)
        self.vel = np.array([direction * speed * np.cos(angle), speed * np.sin(angle)])

    def check_ball(self):
        if 0.4 <= self.pos[0] <= 1.1 and self.left_paddle[1] - 0.1 <= self.pos[1] <= self.left_paddle[1] + self.paddle_height + 0.1 and self.vel[0] <= 0:
            self.bounce(self.left_paddle, 1)

        if 8.9 <= self.pos[0] <= 9.6 and self.right_paddle[1] - 0.1 <= self.pos[1] <= self.right_paddle[1] + self.paddle_height + 0.1 and self.vel[0] >= 0:
            self.bounce(self.right_paddle, -1)

    def reset(self):
        self.pos, self.vel, self.left_paddle, self.right_paddle = np.array([5.0, 5.0]), self.random_vel(), np.array([0.5, 4.0]), np.array([9.0, 4.0])

    def random_vel(self):
        vel = np.array([np.random.choice([-1.0, 1.0]), np.random.uniform(-0.5, 0.5)])
        return vel / np.linalg.norm(vel) * np.hypot(1.0, 0.5)

    def step(self, dt=None, action=None):
        if dt is None:
            dt = self.dt

        if (self.pos[1] >= 10 and self.vel[1] > 0) or (self.pos[1] <= 0 and self.vel[1] < 0):
            self.vel[1] *= -1

        self.check_ball()

        if self.pos[0] <= 0:
            self.reset()

        elif self.pos[0] >= 10:
            self.reset()

        if action is not None:
            self.move_paddle_action(action, dt)

        self.pos += self.vel * dt * 6


def set_dt(self, dt):
        self.physics.dt = float(dt)