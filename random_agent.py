from lego_env import LegoEnv

def test_environment():
    env = LegoEnv(grid_size=(5, 5, 5))
    state, info = env.reset()
    
    print("Agent-Environment Interface Initialized.")
    print(f"Initial State Shape: {state.shape}")
    
    terminated = False
    step_count = 0
    total_reward = 0

    while not terminated:
        action = env.action_space.sample() # The agent chooses blindly
        next_state, reward, terminated, truncated, info = env.step(action)
        
        total_reward += reward
        step_count += 1
        
        print(f"Step {step_count}: Action {action} | Reward: {reward}")
        
    print(f"\nEpisode Terminated: {info.get('reason')}")
    print(f"Total Return (G_t): {total_reward}")

if __name__ == "__main__":
    test_environment()