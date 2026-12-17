import React, { useState } from 'react';
import './App.css';

function App() {
  const [image, setImage] = useState(null);
  const [imageBase64, setImageBase64] = useState('');
  const [prediction, setPrediction] = useState(null);
  const [adversarialResult, setAdversarialResult] = useState(null);
  const [attackType, setAttackType] = useState('fgsm');
  const [epsilon, setEpsilon] = useState(0.3);
  const [loading, setLoading] = useState(false);

  const API_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

  const handleImageUpload = (e) => {
    const file = e.target.files[0];
    if (file) {
      const reader = new FileReader();
      reader.onloadend = () => {
        setImage(reader.result);
        setImageBase64(reader.result.split(',')[1]);
        setPrediction(null);
        setAdversarialResult(null);
      };
      reader.readAsDataURL(file);
    }
  };

  const handlePredict = async () => {
    if (!imageBase64) return;
    setLoading(true);
    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: imageBase64 }),
      });
      const data = await response.json();
      setPrediction(data);
    } catch (error) {
      console.error('Prediction error:', error);
    }
    setLoading(false);
  };

  const handleAttack = async () => {
    if (!imageBase64 || !prediction) return;
    setLoading(true);
    try {
      const response = await fetch(`${API_URL}/attack`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image: imageBase64,
          true_label: prediction.prediction,
          attack_type: attackType,
          epsilon: epsilon,
        }),
      });
      const data = await response.json();
      setAdversarialResult(data);
    } catch (error) {
      console.error('Attack error:', error);
    }
    setLoading(false);
  };

  return (
    <div className="App">
      <header className="App-header">
        <h1>Adversarial ML Defense Demo</h1>
      </header>

      <main className="App-main">
        <section className="upload-section">
          <h2>Upload Image</h2>
          <input type="file" accept="image/*" onChange={handleImageUpload} />
          {image && <img src={image} alt="Uploaded" className="preview-image" />}
        </section>

        <section className="prediction-section">
          <h2>Prediction</h2>
          <button onClick={handlePredict} disabled={!imageBase64 || loading}>
            {loading ? 'Processing...' : 'Predict'}
          </button>
          {prediction && (
            <div className="result">
              <p>Predicted Class: <strong>{prediction.prediction}</strong></p>
              <p>Confidence: <strong>{(prediction.confidence * 100).toFixed(2)}%</strong></p>
            </div>
          )}
        </section>

        <section className="attack-section">
          <h2>Adversarial Attack</h2>
          <div className="controls">
            <label>
              Attack Type:
              <select value={attackType} onChange={(e) => setAttackType(e.target.value)}>
                <option value="fgsm">FGSM</option>
                <option value="pgd">PGD</option>
                <option value="bim">BIM</option>
              </select>
            </label>
            <label>
              Epsilon: {epsilon}
              <input
                type="range"
                min="0.01"
                max="0.5"
                step="0.01"
                value={epsilon}
                onChange={(e) => setEpsilon(parseFloat(e.target.value))}
              />
            </label>
          </div>
          <button onClick={handleAttack} disabled={!prediction || loading}>
            Generate Adversarial Example
          </button>
          {adversarialResult && (
            <div className="result">
              <img
                src={`data:image/png;base64,${adversarialResult.adversarial_image}`}
                alt="Adversarial"
                className="preview-image"
              />
              <p>Original Prediction: <strong>{adversarialResult.original_prediction}</strong></p>
              <p>Adversarial Prediction: <strong>{adversarialResult.adversarial_prediction}</strong></p>
              <p>Confidence: <strong>{(adversarialResult.confidence * 100).toFixed(2)}%</strong></p>
              <p>Perturbation: <strong>{adversarialResult.perturbation_magnitude.toFixed(4)}</strong></p>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}

export default App;
