import argparse, json
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
from src.model import build_model

NORM = ([.485,.456,.406], [.229,.224,.225])
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data', default='dataset/processed')
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=.001)
    args=ap.parse_args()
    train_tf=transforms.Compose([transforms.Resize((224,224)), transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15), transforms.ColorJitter(.15,.15,.1), transforms.ToTensor(),
        transforms.Normalize(*NORM)])
    eval_tf=transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(), transforms.Normalize(*NORM)])
    train_ds=datasets.ImageFolder(Path(args.data)/'train', transform=train_tf)
    val_ds=datasets.ImageFolder(Path(args.data)/'val', transform=eval_tf)
    if train_ds.classes != val_ds.classes: raise ValueError('Train/validation classes do not match')
    train_dl=DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_dl=DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=build_model(len(train_ds.classes), pretrained=True).to(device)
    criterion=nn.CrossEntropyLoss()
    optimizer=torch.optim.AdamW(model.parameters(), lr=args.lr)
    Path('models').mkdir(exist_ok=True); best=0
    for epoch in range(args.epochs):
        for training, loader in ((True,train_dl),(False,val_dl)):
            model.train(training); total=correct=loss_sum=0
            ctx=torch.enable_grad() if training else torch.no_grad()
            with ctx:
                for x,y in tqdm(loader, leave=False):
                    x,y=x.to(device),y.to(device)
                    if training: optimizer.zero_grad()
                    out=model(x); loss=criterion(out,y)
                    if training: loss.backward(); optimizer.step()
                    loss_sum += loss.item()*len(y); correct += (out.argmax(1)==y).sum().item(); total += len(y)
            acc=correct/max(total,1); avg=loss_sum/max(total,1)
            print(f'Epoch {epoch+1}/{args.epochs} {"train" if training else "val"} loss={avg:.4f} acc={acc:.4f}')
            if not training and acc>best:
                best=acc
                torch.save({'model_state_dict':model.state_dict(),'class_names':train_ds.classes}, 'models/best_model.pth')
                Path('models/class_names.json').write_text(json.dumps(train_ds.classes, indent=2), encoding='utf-8')
    print('Best validation accuracy:', round(best,4))

if __name__ == '__main__': main()
