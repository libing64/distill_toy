import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
import time
from models import TeacherNet, StudentNet
from utils import get_data_loaders

def distillation_loss(student_logits, teacher_logits, labels, T, alpha):
    # Standard Cross Entropy Loss
    hard_loss = F.cross_entropy(student_logits, labels)
    
    # Distillation Loss (KL Divergence)
    # T: Temperature
    # alpha: Weight for Soft Target Loss
    
    # Soften the logits
    soft_teacher = F.softmax(teacher_logits / T, dim=1)
    soft_student = F.log_softmax(student_logits / T, dim=1)
    
    # KL Divergence Loss
    # Note: nn.KLDivLoss expects log_softmax input and standard softmax target (or log_softmax depending on log_target)
    # batchmean is the standard reduction for KLDivLoss
    distill_loss = nn.KLDivLoss(reduction='batchmean')(soft_student, soft_teacher) * (T * T)
    
    loss = alpha * hard_loss + (1 - alpha) * distill_loss
    return loss

def train_distill(student, teacher, device, train_loader, optimizer, epoch, T=5.0, alpha=0.7):
    student.train()
    teacher.eval()
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        
        # Get student logits
        student_output = student(data)
        
        # Get teacher logits (no grad)
        with torch.no_grad():
            teacher_output = teacher(data)
            
        loss = distillation_loss(student_output, teacher_output, target, T, alpha)
        loss.backward()
        optimizer.step()
        
        if batch_idx % 100 == 0:
            print(f'Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)} ({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss.item():.6f}')

def test(model, device, test_loader):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.cross_entropy(output, target, reduction='sum').item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    acc = 100. * correct / len(test_loader.dataset)
    print(f'\nTest set: Average loss: {test_loss:.4f}, Accuracy: {correct}/{len(test_loader.dataset)} ({acc:.2f}%)\n')
    return acc

def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader = get_data_loaders()

    # Load Teacher
    teacher = TeacherNet().to(device)
    try:
        teacher.load_state_dict(torch.load("teacher_model.pth", map_location=device))
        print("Loaded teacher model.")
    except FileNotFoundError:
        print("Teacher model not found! Please run train_teacher.py first.")
        return

    # Initialize Student
    student = StudentNet().to(device)
    optimizer = optim.Adam(student.parameters(), lr=0.001)

    # Distillation Params
    T = 4.0
    alpha = 0.5

    start_time = time.time()
    for epoch in range(1, 6):
        train_distill(student, teacher, device, train_loader, optimizer, epoch, T, alpha)
        test(student, device, test_loader)
    
    print(f"Distillation time: {time.time() - start_time:.2f}s")
    
    torch.save(student.state_dict(), "student_distilled.pth")
    print("Distilled student model saved to student_distilled.pth")

if __name__ == '__main__':
    main()

