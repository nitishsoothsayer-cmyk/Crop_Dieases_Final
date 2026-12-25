import argparse
from pathlib import Path
import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from src.model import build_model

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',default='dataset/processed'); args=ap.parse_args()
    ckpt=Path('models/best_model.pth')
    if not ckpt.exists(): raise FileNotFoundError('Train model first: models/best_model.pth missing')
    tf=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    ds=datasets.ImageFolder(Path(args.data)/'test',transform=tf)
    dl=DataLoader(ds,batch_size=32,shuffle=False)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data=torch.load(ckpt,map_location=device); names=data['class_names']
    model=build_model(len(names)); model.load_state_dict(data['model_state_dict']); model.to(device).eval()
    yt,yp=[],[]
    with torch.no_grad():
        for x,y in dl: yp += model(x.to(device)).argmax(1).cpu().tolist(); yt += y.tolist()
    report=classification_report(yt,yp,labels=list(range(len(names))),target_names=names,zero_division=0)
    print(report); Path('reports').mkdir(exist_ok=True)
    Path('reports/classification_report.txt').write_text(report,encoding='utf-8')
    cm=confusion_matrix(yt,yp,labels=list(range(len(names))))
    fig,ax=plt.subplots(figsize=(max(10,len(names)*.4),max(8,len(names)*.4)))
    ConfusionMatrixDisplay(cm,display_labels=names).plot(ax=ax,xticks_rotation=90,colorbar=False)
    plt.tight_layout(); plt.savefig('reports/confusion_matrix.png',dpi=160)
    print('Saved reports/')

if __name__ == '__main__': main()
