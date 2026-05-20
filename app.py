import os
import json
import pickle
import numpy as np
from flask import Flask, render_template, request, jsonify
from adaline import AdalineClassifier

app = Flask(__name__)

# Variáveis globais para armazenar os modelos e o scaler carregados em memória
adaline_model = None
mlp_model = None
scaler = None

def load_artifacts():
    """Carrega os modelos treinados e o scaler do diretório 'models/'"""
    global adaline_model, mlp_model, scaler
    try:
        with open('models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('models/adaline_model.pkl', 'rb') as f:
            adaline_model = pickle.load(f)
        with open('models/mlp_model.pkl', 'rb') as f:
            mlp_model = pickle.load(f)
        print("Modelos e Scaler carregados com sucesso de 'models/'.")
        return True
    except Exception as e:
        print(f"Erro ao carregar os artefatos de modelo: {e}")
        return False

# Rota principal - Dashboard de Performance
@app.route('/')
def index():
    # Tenta carregar as métricas salvas em JSON
    metrics = None
    metrics_path = 'static/metrics.json'
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, 'r') as f:
                metrics = json.load(f)
        except Exception as e:
            print(f"Erro ao ler metrics.json: {e}")
            
    # Caso as métricas ou modelos ainda não estejam gerados, exibe instruções ou valores vazios
    return render_template('index.html', metrics=metrics)

# Rota de Predição (Simulador de Tráfego)
@app.route('/predict', methods=['POST'])
def predict():
    global adaline_model, mlp_model, scaler
    
    # Se os modelos não estão carregados, tenta carregá-los em tempo de execução
    if adaline_model is None or mlp_model is None or scaler is None:
        success = load_artifacts()
        if not success:
            return jsonify({
                "error": "Modelos não foram encontrados. Por favor, execute train.py primeiro."
            }), 500

    try:
        # Recebe os dados em formato JSON
        data = request.get_json()
        if not data:
            return jsonify({"error": "Dados inválidos ou vazios."}), 400

        # Mapeia os dados do formulário nas 17 features na mesma ordem que o treino
        # As chaves correspondem às enviadas pelo frontend
        feature_vector = [
            float(data.get('packet_size', 0.0)),
            float(data.get('inter_arrival_time', 0.0)),
            int(data.get('src_port', 0)),
            int(data.get('dst_port', 0)),
            float(data.get('packet_count_5s', 0.0)),
            float(data.get('mean_packet_size', 0.0)),
            float(data.get('spectral_entropy', 0.0)),
            float(data.get('frequency_band_energy', 0.0)),
            1 if data.get('protocol_type') == 'TCP' else 0,
            1 if data.get('protocol_type') == 'UDP' else 0,
            1 if data.get('src_ip') == '192.168.1.2' else 0,
            1 if data.get('src_ip') == '192.168.1.3' else 0,
            1 if data.get('dst_ip') == '192.168.1.5' else 0,
            1 if data.get('dst_ip') == '192.168.1.6' else 0,
            1 if 'FIN' in data.get('tcp_flags', []) else 0,
            1 if 'SYN' in data.get('tcp_flags', []) else 0,
            1 if 'SYN-ACK' in data.get('tcp_flags', []) else 0,
        ]

        # Converter para array numpy 2D (1 amostra) e aplicar padronização
        features_arr = np.array([feature_vector])
        features_scaled = scaler.transform(features_arr)

        model_choice = data.get('model', 'mlp').lower()
        
        if model_choice == 'adaline':
            # Predição Adaline
            prediction = int(adaline_model.predict(features_scaled)[0])
            # Calculando um valor contínuo de ativação
            activation_val = float(adaline_model.activation(features_scaled)[0])
            # Mapeia ativação para uma pseudo-probabilidade via função Sigmoide
            probability = 1.0 / (1.0 + np.exp(-activation_val))
            model_name = "Adaline (Implementado do Zero)"
        else:
            # Predição MLP Scikit-Learn
            prediction = int(mlp_model.predict(features_scaled)[0])
            # Probabilidade real fornecida pelo MLP (Softmax/Sigmoide na saída)
            probability = float(mlp_model.predict_proba(features_scaled)[0, 1])
            model_name = "Perceptron Multicamadas (MLP - Scikit-Learn)"

        result_label = "Ataque" if prediction == 1 else "Normal"
        
        return jsonify({
            "status": "success",
            "prediction": result_label,
            "prediction_code": prediction,
            "probability": round(probability * 100, 2),
            "model": model_name
        })

    except Exception as e:
        return jsonify({"error": f"Erro interno na predição: {str(e)}"}), 500

if __name__ == '__main__':
    # Garante que os modelos estejam carregados no início
    load_artifacts()
    # Inicia o servidor Flask na porta 5000
    app.run(host='0.0.0.0', port=5000, debug=True)
