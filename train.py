import os
import json
import pickle
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for generating plots in scripts
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc
)
from adaline import AdalineClassifier

# Configurações estéticas dos gráficos
sns.set_theme(style="darkgrid")
plt.rcParams.update({
    'figure.facecolor': '#1e1e2f',
    'axes.facecolor': '#1e1e2f',
    'text.color': '#ffffff',
    'axes.labelcolor': '#ffffff',
    'xtick.color': '#cccccc',
    'ytick.color': '#cccccc',
    'axes.titlecolor': '#ffffff'
})

def main():
    print("Iniciando pipeline de Data Science...")
    
    # 1. Carregar base de dados
    dataset_path = 'embedded_system_network_security_dataset.csv'
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset não encontrado em: {dataset_path}")
        
    df = pd.read_csv(dataset_path)
    print(f"Dataset carregado com sucesso. Dimensões: {df.shape}")
    
    # 2. Tratar colunas booleanas/one-hot para inteiros (1/0)
    bool_cols = df.select_dtypes(include=['bool']).columns
    df[bool_cols] = df[bool_cols].astype(int)
    
    # Converter label para inteiro
    df['label'] = df['label'].astype(int)
    
    # Separar Features (X) e Target (y)
    X = df.drop(columns=['label'])
    y = df['label']
    
    # 3. Dividir em Treino (80%) e Teste (20%) com random_state=42
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Dados originais: Treino={X_train.shape[0]} (Ataques={y_train.sum()}), Teste={X_test.shape[0]} (Ataques={y_test.sum()})")
    
    # Balancear o conjunto de treino via superamostragem (oversampling) da classe de ataque (1)
    # Isso evita que os modelos convirjam para apenas prever a classe majoritária (tráfego normal)
    c0 = X_train[y_train == 0]
    c1 = X_train[y_train == 1]
    c1_over = c1.sample(len(c0), replace=True, random_state=42)
    
    X_train_bal = pd.concat([c0, c1_over])
    y_train_bal = pd.concat([pd.Series(0, index=c0.index), pd.Series(1, index=c1_over.index)])
    
    # Embaralhar os dados balanceados
    shuffle_idx = np.random.RandomState(42).permutation(X_train_bal.shape[0])
    X_train_bal = X_train_bal.iloc[shuffle_idx]
    y_train_bal = y_train_bal.iloc[shuffle_idx]
    
    print(f"Dados de treino balanceados: Total={X_train_bal.shape[0]} (Normais={len(c0)}, Ataques={len(c1_over)})")
    
    # 4. Padronizar features (Scaler)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_bal)
    X_test_scaled = scaler.transform(X_test)
    
    # Salvar o scaler
    os.makedirs('models', exist_ok=True)
    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print("Scaler salvo em 'models/scaler.pkl'")
    
    # 5. Treinar modelo Adaline (implementado do zero)
    # Com SGD, 100 épocas e learning_rate=0.01 fornecem uma convergência rápida e excelente
    adaline = AdalineClassifier(learning_rate=0.01, epochs=100, random_state=42)
    adaline.fit(X_train_scaled, y_train_bal.values)
    
    # Salvar modelo Adaline
    with open('models/adaline_model.pkl', 'wb') as f:
        pickle.dump(adaline, f)
    print("Modelo Adaline treinado e salvo em 'models/adaline_model.pkl'")
    
    # 6. Treinar modelo MLP (Multilayer Perceptron) via Scikit-Learn
    # Adicionando early_stopping=True para interromper quando convergir e evitar warnings de iteração
    mlp = MLPClassifier(
        hidden_layer_sizes=(16, 8),
        activation='relu',
        solver='adam',
        max_iter=1000,
        early_stopping=True,
        random_state=42
    )
    mlp.fit(X_train_scaled, y_train_bal.values)
    
    # Salvar modelo MLP
    with open('models/mlp_model.pkl', 'wb') as f:
        pickle.dump(mlp, f)
    print("Modelo MLP treinado e salvo em 'models/mlp_model.pkl'")
    
    # 7. Avaliar Modelos no Conjunto de Teste
    # Adaline
    y_pred_ada = adaline.predict(X_test_scaled)
    y_score_ada = adaline.activation(X_test_scaled)  # Saída linear como score contínuo para ROC
    
    # MLP
    y_pred_mlp = mlp.predict(X_test_scaled)
    y_score_mlp = mlp.predict_proba(X_test_scaled)[:, 1]  # Probabilidade da classe positiva para ROC
    
    # Métricas Adaline
    metrics_ada = {
        "accuracy": float(accuracy_score(y_test, y_pred_ada)),
        "precision": float(precision_score(y_test, y_pred_ada)),
        "recall": float(recall_score(y_test, y_pred_ada)),
        "f1": float(f1_score(y_test, y_pred_ada)),
        "auc": float(auc(*roc_curve(y_test, y_score_ada)[:2]))
    }
    
    # Métricas MLP
    metrics_mlp = {
        "accuracy": float(accuracy_score(y_test, y_pred_mlp)),
        "precision": float(precision_score(y_test, y_pred_mlp)),
        "recall": float(recall_score(y_test, y_pred_mlp)),
        "f1": float(f1_score(y_test, y_pred_mlp)),
        "auc": float(auc(*roc_curve(y_test, y_score_mlp)[:2]))
    }
    
    # Salvar métricas em JSON
    metrics_data = {
        "adaline": metrics_ada,
        "mlp": metrics_mlp
    }
    
    os.makedirs('static', exist_ok=True)
    with open('static/metrics.json', 'w') as f:
        json.dump(metrics_data, f, indent=4)
    print("Métricas salvas em 'static/metrics.json'")
    
    # 8. Gerar e Salvar Imagens de Avaliação
    os.makedirs('static/images', exist_ok=True)
    
    # Matriz de Confusão Adaline
    plt.figure(figsize=(6, 5))
    cm_ada = confusion_matrix(y_test, y_pred_ada)
    sns.heatmap(cm_ada, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Normal', 'Ataque'], yticklabels=['Normal', 'Ataque'],
                annot_kws={'size': 14, 'weight': 'bold'})
    plt.title('Matriz de Confusão - Adaline (Do Zero)', fontsize=14, pad=15)
    plt.ylabel('Classe Real', fontsize=12)
    plt.xlabel('Classe Prevista', fontsize=12)
    plt.tight_layout()
    plt.savefig('static/images/adaline_confusion_matrix.png', dpi=150, facecolor='#1e1e2f')
    plt.close()
    
    # Matriz de Confusão MLP
    plt.figure(figsize=(6, 5))
    cm_mlp = confusion_matrix(y_test, y_pred_mlp)
    sns.heatmap(cm_mlp, annot=True, fmt='d', cmap='Purples', cbar=False,
                xticklabels=['Normal', 'Ataque'], yticklabels=['Normal', 'Ataque'],
                annot_kws={'size': 14, 'weight': 'bold'})
    plt.title('Matriz de Confusão - MLP (Scikit-Learn)', fontsize=14, pad=15)
    plt.ylabel('Classe Real', fontsize=12)
    plt.xlabel('Classe Prevista', fontsize=12)
    plt.tight_layout()
    plt.savefig('static/images/mlp_confusion_matrix.png', dpi=150, facecolor='#1e1e2f')
    plt.close()
    
    # Curva ROC comparativa
    plt.figure(figsize=(7, 6))
    
    # Adaline ROC
    fpr_a, tpr_a, _ = roc_curve(y_test, y_score_ada)
    plt.plot(fpr_a, tpr_a, color='#3498db', lw=3, label=f'Adaline (AUC = {metrics_ada["auc"]:.4f})')
    
    # MLP ROC
    fpr_m, tpr_m, _ = roc_curve(y_test, y_score_mlp)
    plt.plot(fpr_m, tpr_m, color='#9b59b6', lw=3, label=f'MLP (AUC = {metrics_mlp["auc"]:.4f})')
    
    # Linha aleatória
    plt.plot([0, 1], [0, 1], color='#e74c3c', lw=2, linestyle='--', label='Classificador Aleatório')
    
    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.02])
    plt.xlabel('Taxa de Falsos Positivos (FPR)', fontsize=12)
    plt.ylabel('Taxa de Verdadeiros Positivos (TPR)', fontsize=12)
    plt.title('Comparação de Curvas ROC', fontsize=14, pad=15)
    plt.legend(loc="lower right", facecolor='#1e1e2f', edgecolor='#ffffff')
    plt.tight_layout()
    plt.savefig('static/images/roc_curves.png', dpi=150, facecolor='#1e1e2f')
    plt.close()
    
    print("Gráficos salvos com sucesso na pasta 'static/images/'.")
    print("Pipeline de Data Science concluído com sucesso!")

if __name__ == '__main__':
    main()
