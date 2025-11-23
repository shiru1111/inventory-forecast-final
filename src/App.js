import React, { useState, useEffect } from "react";
import * as tf from "@tensorflow/tfjs";

export default function InventoryPredictor() {
  const [products, setProducts] = useState([]);
  const [model, setModel] = useState(null);
  const [status, setStatus] = useState("Initializing...");
  const [hasPredicted, setHasPredicted] = useState(false); // Locks the button after use

  // 1. Setup: Train Model & Fetch Data (Runs once on load)
  useEffect(() => {
    async function setup() {
      setStatus("Training Model...");

      // --- A. Train the Model ---
      // Training Data (Stock, Sales, LeadTime)
      const trainingData = tf.tensor2d([
        [20, 50, 3], // Low stock, High Sales -> Reorder
        [5, 30, 5],  // Critical -> Reorder
        [15, 10, 4], // Sufficient -> Safe
        [80, 60, 2], // High stock -> Safe
        [2, 50, 3],  // Empty -> Reorder
      ]);
      
      // Labels: 1 = Reorder, 0 = Safe
      const outputData = tf.tensor2d([[1], [1], [0], [0], [1]]);

      const newModel = tf.sequential();
      newModel.add(tf.layers.dense({ inputShape: [3], units: 8, activation: "relu" }));
      newModel.add(tf.layers.dense({ units: 1, activation: "sigmoid" }));
      newModel.compile({ optimizer: "adam", loss: "binaryCrossentropy", metrics: ["accuracy"] });

      await newModel.fit(trainingData, outputData, { epochs: 200 });
      setModel(newModel);

      // --- B. Fetch Data & Force "Safe" Status ---
      setStatus("Fetching Data...");
      try {
        const response = await fetch("http://localhost:3001/products");
        const data = await response.json();
        
        // FORCE ALL TO "Safe" INITIALLY
        const safeData = data.map(item => ({ ...item, prediction: "Safe" }));
        setProducts(safeData);
        
        setStatus("System Ready.");
      } catch (error) {
        setStatus("Error: Ensure json-server is running.");
      }
    }
    setup();
  }, []);

  // 2. The Prediction Logic (Runs only when button is clicked)
  const handlePredict = async () => {
    if (!model || hasPredicted) return;

    setStatus("Analyzing Inventory...");
    
    // Artificial delay to visualize the "Thinking" phase
    await new Promise(r => setTimeout(r, 500));

    const analyzedProducts = await Promise.all(
      products.map(async (item) => {
        // Convert data to Tensor
        const input = tf.tensor2d([[
          item.currentInventory,
          item.avgSalesPerWeek,
          item.leadTimeDays
        ]]);
        
        // Run Prediction
        const result = model.predict(input);
        const value = (await result.data())[0]; // Get probability (0 to 1)
        
        // Update status ONLY if detects a shortage (> 0.5)
        return { ...item, prediction: value > 0.5 ? "REORDER" : "Safe" };
      })
    );

    setProducts(analyzedProducts);
    setStatus("Prediction Complete.");
    setHasPredicted(true); // DISABLE BUTTON PERMANENTLY
  };

  return (
    <div style={{ padding: "30px", fontFamily: "Arial, sans-serif", maxWidth: "1000px", margin: "0 auto" }}>
      
      {/* Header */}
      <div style={{ marginBottom: "20px", borderBottom: "2px solid #eee", paddingBottom: "20px" }}>
        <h1>Smart Inventory Forecast</h1>
        
        <div style={{ background: "#f8f9fa", padding: "15px", borderRadius: "8px", border: "1px solid #ddd", display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <h3 style={{ margin: 0, color: "#333" }}>Status: <span style={{ color: "#007bff" }}>{status}</span></h3>
          
          <button 
            onClick={handlePredict} 
            disabled={!model || hasPredicted} // Button dies after one click
            style={{
              padding: "12px 24px",
              fontSize: "16px",
              backgroundColor: hasPredicted ? "#6c757d" : "#28a745", // Grey if done, Green if ready
              color: "white",
              border: "none",
              borderRadius: "5px",
              cursor: hasPredicted ? "not-allowed" : "pointer",
              fontWeight: "bold",
              transition: "0.3s"
            }}
          >
            {hasPredicted ? "Prediction Done" : "Predict Reorder"}
          </button>
        </div>
      </div>

      {/* Dashboard Table */}
      <table style={{ width: "100%", borderCollapse: "collapse", boxShadow: "0 2px 15px rgba(0,0,0,0.1)" }}>
        <thead>
          <tr style={{ background: "#343a40", color: "white", textAlign: "left" }}>
            <th style={{ padding: "12px" }}>Product Name</th>
            <th style={{ padding: "12px" }}>Inventory</th>
            <th style={{ padding: "12px" }}>Avg Sales/Wk</th>
            <th style={{ padding: "12px" }}>Lead Time</th>
            <th style={{ padding: "12px" }}>Status</th>
          </tr>
        </thead>
        <tbody>
          {products.map((p) => (
            <tr key={p.id} style={{ borderBottom: "1px solid #ddd", backgroundColor: "white" }}>
              <td style={{ padding: "12px" }}>{p.productName}</td>
              <td style={{ padding: "12px" }}>{p.currentInventory}</td>
              <td style={{ padding: "12px" }}>{p.avgSalesPerWeek}</td>
              <td style={{ padding: "12px" }}>{p.leadTimeDays}</td>
              <td style={{ padding: "12px", fontWeight: "bold" }}>
                {/* Dynamic Styling: Red for Reorder, Green for Safe */}
                <span style={{ 
                  color: p.prediction === "REORDER" ? "#721c24" : "#155724", 
                  background: p.prediction === "REORDER" ? "#f8d7da" : "#d4edda", 
                  padding: "5px 10px", 
                  borderRadius: "4px",
                  border: p.prediction === "REORDER" ? "1px solid #f5c6cb" : "1px solid #c3e6cb"
                }}>
                  {p.prediction === "REORDER" ? "REORDER" : "Safe"}
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}