import torch
import torch.nn as nn
import time
import os
from models import TeacherNet, StudentNet
from utils import get_data_loaders

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def evaluate_model(model, device, test_loader, name):
    model.eval()
    correct = 0
    total = 0
    start_time = time.time()
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += len(data)
            
    end_time = time.time()
    inference_time = end_time - start_time
    accuracy = 100. * correct / total
    
    return accuracy, inference_time

def get_model_size(path):
    if os.path.exists(path):
        return os.path.getsize(path) / 1024 # KB
    return 0

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    _, test_loader = get_data_loaders(test_batch_size=1) # Batch size 1 for latency measurement

    models_info = [
        {"name": "Teacher", "class": TeacherNet, "path": "teacher_model.pth"},
        {"name": "Student Baseline", "class": StudentNet, "path": "student_baseline.pth"},
        {"name": "Student Distilled", "class": StudentNet, "path": "student_distilled.pth"},
    ]
    
    print(f"{'Model':<20} | {'Params':<10} | {'Size (KB)':<10} | {'Accuracy (%)':<15} | {'Inference (s)':<15}")
    print("-" * 80)
    
    for info in models_info:
        model = info["class"]().to(device)
        try:
            if os.path.exists(info["path"]):
                model.load_state_dict(torch.load(info["path"], map_location=device))
            else:
                print(f"Warning: {info['path']} not found. Skipping evaluation.")
                continue
        except Exception as e:
             print(f"Error loading {info['path']}: {e}")
             continue
            
        params = count_parameters(model)
        size_kb = get_model_size(info["path"])
        acc, inf_time = evaluate_model(model, device, test_loader, info["name"])
        
        print(f"{info['name']:<20} | {params:<10} | {size_kb:<10.2f} | {acc:<15.2f} | {inf_time:<15.4f}")

if __name__ == '__main__':
    main()

