import datetime
import torch
import json
import os
import random
import sys
import numpy as np
import argparse


class SimpleLogger:
    """A simple logger that prints to both console and file."""
    def __init__(self, log_path='training.log'):
        self.terminal = sys.stdout
        self.log_file = open(log_path, "a")  # Use 'a' mode for appending

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()
    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def close(self):
        if not self.log_file.closed:
            self.log_file.close()

    def __del__(self):
        self.close()

def set_seed(seed):
    """
    Sets the seed for various random number generators to ensure reproducibility.
    """
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)  # Numpy module.
    random.seed(seed)  # Python random module.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

class DefaultConfig:
    def __init__(self):
        # =================================================================
        # Basic Training Parameters
        # =================================================================
        self.batch_size = 64
        self.seed = 0
        self.lr = 2e-4


        # =================================================================
        # Other helper parameters (only changed here)
        # =================================================================  
        # beijing_tz = datetime.timezone(datetime.timedelta(hours=8))  # UTC+8, Beijing time
        self.timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


    def save(self, file_path=None):
        """Save configuration to JSON file"""
        if file_path is None:
            # Ensure save directory exists
            os.makedirs(self.results_dir, exist_ok=True)
            file_path = os.path.join(self.results_dir, 'config.json')
        else:
            os.makedirs(os.path.dirname(file_path) or '.', exist_ok=True)

        # Use __dict__ to get all instance attributes
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(self.__dict__, f, indent=4, ensure_ascii=False)
        print(f"✅ Config saved to {file_path}")

    @classmethod
    def from_json(cls, file_path):
        """Load configuration from JSON file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            attrs = json.load(f)
        
        # Create a default instance
        config = cls()
        # Update instance with loaded attributes
        config.__dict__.update(attrs)
        
        print(f"✅ Config loaded from {file_path}")
        return config
    
    def parse_args(self, args=None):
        """Parse command line arguments and update configuration"""
        parser = argparse.ArgumentParser(description='Train model with configurable parameters')
        
        parser.add_argument('--batch_size', type=int)

        #for sampling
        parsed_args = parser.parse_args(args=args)
        
        # Only update user-specified parameters (non-None parameters)
        for key, value in vars(parsed_args).items():
            if value is not None:
                setattr(self, key, value)
        return self
    
    def __str__(self):
        """
        Return a formatted string to print all class configurations.
        """
        settings = "\n".join([f"{key}: {value}" for key, value in self.__dict__.items()])
        return f"===== Training Config Settings =====\n{settings}\n==========================="