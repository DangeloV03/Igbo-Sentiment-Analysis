const textInput = document.getElementById('text-input');
const analyzeBtn = document.getElementById('analyze-btn');
const tfidfResult = document.getElementById('tfidf-result');
const svmResult = document.getElementById('svm-result');
const bertResult = document.getElementById('bert-result');

analyzeBtn.addEventListener('click', async () => {
    const text = textInput.value.trim();
    
    if (!text) {
        alert('Please enter some text to analyze');
        return;
    }

    // Disable button and show loading state
    analyzeBtn.disabled = true;
    analyzeBtn.textContent = 'Analyzing...';
    
    tfidfResult.innerHTML = '<p class="loading">Analyzing...</p>';
    svmResult.innerHTML = '<p class="loading">Analyzing...</p>';
    bertResult.innerHTML = '<p class="loading">Analyzing...</p>';

    try {
        const response = await fetch('/analyze', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ text: text })
        });

        if (!response.ok) {
            throw new Error('Analysis failed');
        }

        const data = await response.json();
        
        // Display results for each model
        displayResult(tfidfResult, data.tfidf);
        displayResult(svmResult, data.svm);
        displayResult(bertResult, data.bert);

    } catch (error) {
        console.error('Error:', error);
        const errorMsg = '<p class="error">Error analyzing text. Please try again.</p>';
        tfidfResult.innerHTML = errorMsg;
        svmResult.innerHTML = errorMsg;
        bertResult.innerHTML = errorMsg;
    } finally {
        analyzeBtn.disabled = false;
        analyzeBtn.textContent = 'Analyze Sentiment';
    }
});

function displayResult(element, result) {
    if (result.error) {
        element.innerHTML = `<p class="error">${result.error}</p>`;
        return;
    }

    const sentimentClass = result.sentiment.toLowerCase();
    element.innerHTML = `
        <div class="sentiment ${sentimentClass}">${result.sentiment}</div>
        <div class="confidence">Confidence: ${(result.confidence * 100).toFixed(1)}%</div>
    `;
}
