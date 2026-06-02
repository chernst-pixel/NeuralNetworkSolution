# Neural Network Solution  

Dieses Projekt ist eine eigenständige Implementierung eines neuronalen Netzes mit dem Ziel,  
die grundlegenden Konzepte des Machine Learnings praxisnah zu erlernen und besser zu verstehen.

## Projektübersicht  

Das neuronale Netz wird anhand des **MNIST‑Datensatzes** (handgeschriebene Ziffern 0–9) trainiert.  
Zusätzlich bietet das Projekt die Möglichkeit, eigene Ziffern zu zeichnen, 
um Vorhersagen außerhalb des klassischen Trainingsdatensatzes zu testen.  

## Motivation & Lernziel  

Dieses Projekt dient primär Lernzwecken und verfolgt das Ziel, folgende Aspekte besser zu verstehen:  

- Aufbau und Funktionsweise neuronaler Netze  
- Trainingsprozess (Forward- und Backpropagation)  
- Einfluss von Netzwerkarchitektur auf die Genauigkeit  

  
## Bekannte Einschränkungen  

1. Trainingszeit
  Da das Netzwerk vollständig von Grund auf in C# implementiert wurde:
    - ist das Training vergleichsweise rechenintensiv
    - dauert deutlich länger als bei optimierten Frameworks

2. Fehlklassifikationen ähnlicher Ziffern
  Das Modell neigt dazu, visuell ähnliche Ziffern zu verwechseln, zum Beispiel:
    - 9 → 3
    - 5 → 6
    - 4 → 9
      
    Dies liegt daran, dass sich ähnliche Formen in den gelernten Features überschneiden.

## Mögliche Erweiterungen  

- Batch Normalization  
- GPU-Optimierung  
- Dropout zur Regularisierung  

## Architektur  
- Input: 28 × 28 (Graustufenbild)
  
- Layer  1: Convolution (16 Filter, 5 x 5 Kernel, Stride = 1)
- Layer  2: ReLU
  
- Layer  3: Max Pooling (2D)
  
- Layer  4: Convolution (32 Filter, 5 x 5 Kernel, Stride = 1)
- Layer  5: ReLU
  
- Layer  6: Max Pooling (2D)
  
- Layer  7: Global Average Pooling
  
- Layer  8: Fully Connected (128 Neuronen)
- Layer  9: ReLU
  
- Layer 10: Fully Connected (10 Neuronen)
  
- Output: Softmax + Cross-Entropy Loss 

## Ergebnisse nach 10 Epochen  
- Genauigkeit: 98,65%  
- Korrekte Vorhersagen: 9 865  
- Falsche Vorhersagen: 135  
- Durchschnittliche Sicherheit: 98,74%  
