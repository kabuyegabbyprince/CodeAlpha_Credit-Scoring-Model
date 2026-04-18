// Feature configs with ranges
const features = {
    age: {min: 18, max: 80, step: 1, valId: 'age-val'},
    income: {min: 10000, max: 200000, step: 5000, valId: 'income-val', formatter: v => '$' + v.toLocaleString()},
    debt_ratio: {min: 0, max: 1, step: 0.01, valId: 'debt_ratio-val', precision: 2},
    months_loan: {min: 1, max: 360, step: 1, valId: 'months_loan-val'},
    late_payments: {min: 0, max: 10, step: 1, valId: 'late_payments-val'},
    credit_util: {min: 0, max: 1, step: 0.01, valId: 'credit_util-val', precision: 2},
    num_credit_lines: {min: 1, max: 15, step: 1, valId: 'num_credit_lines-val'},
    recent_inquiries: {min: 0, max: 5, step: 1, valId: 'recent_inquiries-val'}
};

let chart;

document.addEventListener('DOMContentLoaded', initApp);

function initApp() {
    initSliders();
}

function initSliders() {
    Object.entries(features).forEach(([name, config]) => {
        const slider = document.getElementById(name);
        const valSpan = document.getElementById(config.valId);
        
        slider.addEventListener('input', () => {
            const value = parseFloat(slider.value);
            valSpan.textContent = config.formatter ? 
                config.formatter(value) : 
                (config.precision ? value.toFixed(config.precision) : Math.round(value));
        });
    });
}

async function predictRisk() {
    const formData = {
        age: parseFloat(document.getElementById('age').value),
        income: parseFloat(document.getElementById('income').value),
        debt_ratio: parseFloat(document.getElementById('debt_ratio').value),
        months_loan: parseFloat(document.getElementById('months_loan').value),
        late_payments: parseFloat(document.getElementById('late_payments').value),
        credit_util: parseFloat(document.getElementById('credit_util').value),
        num_credit_lines: parseFloat(document.getElementById('num_credit_lines').value),
        recent_inquiries: parseFloat(document.getElementById('recent_inquiries').value)
    };

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(formData)
        });

        const result = await response.json();
        
        showResult(result);
        drawChart(result);
    } catch (error) {
        console.error('Prediction error:', error);
        document.getElementById('result').innerHTML = '<div class="error">Prediction failed</div>';
    }
}

function showResult(data) {
    const resultDiv = document.getElementById('result');
    
    const prob = data.good_credit_prob * 100;
    const riskClass = data.risk_level.toLowerCase().replace(' ', '-');
    
    resultDiv.innerHTML = `
        <div class="risk-badge ${riskClass}">
            <div class="risk-label">${data.risk_level}</div>
            <div class="prob">${prob.toFixed(1)}% Good Credit</div>
        </div>
        <div class="model-votes">
            ${Object.entries(data.model_votes).map(([model, prob]) => 
                `<div class="model-vote">
                    <div class="model-name">${model}</div>
                    <div class="model-prob">${(prob*100).toFixed(1)}%</div>
                </div>`
            ).join('')}
        </div>
    `;
    
    resultDiv.classList.add('show', riskClass);
    
    // Auto fade after 5s for continuous use
    setTimeout(() => resultDiv.classList.remove('show'), 5000);
}

function drawChart(data) {
    const ctx = document.getElementById('risk-chart').getContext('2d');
    
    if (chart) chart.destroy();
    
    chart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['Good Credit', 'Bad Credit'],
            datasets: [{
                data: [data.good_credit_prob * 100, 100 - data.good_credit_prob * 100],
                backgroundColor: ['#27ae60', '#e74c3c'],
                borderWidth: 0
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { position: 'bottom', labels: { color: '#333', font: { size: 14 } } }
            }
        }
    });
}

function resetForm() {
    Object.entries(features).forEach(([name]) => {
        const slider = document.getElementById(name);
        slider.value = 45; // reset to defaults
        slider.dispatchEvent(new Event('input'));
    });
    document.getElementById('result').classList.remove('show');
    if (chart) {
        chart.destroy();
        chart = null;
    }
}

// Keyboard shortcuts
document.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        predictRisk();
    } else if (e.key === 'Escape') {
        resetForm();
    }
});

