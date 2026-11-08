import gymnasium as gym
import gym_aloha  # registers environments


def main():
    env = gym.make("gym_aloha/AlohaTransferCube-v0")
    try:
        observation, info = env.reset(seed=42)
        print("Observation space:", env.observation_space)
        print("Action space:", env.action_space)

        for _ in range(100):
            action = env.action_space.sample()
            observation, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                observation, info = env.reset()
        print("Simulation smoke test passed")
    finally:
        env.close()


if __name__ == "__main__":
    main()