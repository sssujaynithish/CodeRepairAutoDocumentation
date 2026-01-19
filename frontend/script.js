const API_BASE_URL = 'http://127.0.0.1:8000';


// DOM Elements
const inputCode = document.getElementById('inputCode');
const outputCode = document.getElementById('outputCode');
const repairBtn = document.getElementById('repairBtn');

const languageSelect = document.getElementById('language');
const loadingOverlay = document.getElementById('loadingOverlay');
const docPanel = document.getElementById('docPanel');
const documentation = document.getElementById('documentation');
const downloadMd = document.getElementById('downloadMd');
const downloadPdf = document.getElementById('downloadPdf');


// SINGLE SOURCE OF TRUTH
let documentData = null;

// Event Listeners
repairBtn.addEventListener('click', repairCode);


downloadMd.addEventListener('click', downloadMarkdown);
downloadPdf.addEventListener('click', downloadPDF);

// ============================
// REPAIR CODE (AI RUNS ONCE)
// ============================
async function repairCode() {
    const code = inputCode.value.trim();
    const language = languageSelect.value;

    if (!code) {
        alert('Please enter some code to repair.');
        return;
    }

    showLoading(true);

    try {
        const response = await fetch(`${API_BASE_URL}/api/repair`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ code, language })
        });

        const data = await response.json();

        if (data.status !== 'success') {
            throw new Error(data.detail || 'Repair failed');
        }

        // LOCK DATA
            const rawOutput = data.fixed_code || data.repaired_code;
            const parsed = splitRepairOutput(rawOutput);

            documentData = {
                buggy_code: code,
                fixed_code: parsed.fixedCode,
                explanation: parsed.explanation
            };



        outputCode.textContent = documentData.fixed_code;
        showDocumentation();
       

    } catch (error) {
        console.error(error);
        outputCode.textContent = `Error: ${error.message}`;
    } finally {
        showLoading(false);
    }
}

// ===================================
// SHOW DOCUMENTATION (NO AI)
// ===================================
function showDocumentation() {
    if (!documentData) {
        alert('Repair code first.');
        return;
    }

    documentation.innerHTML = `
        <h3>Original Buggy Code</h3>
        <pre>${escapeHtml(documentData.buggy_code)}</pre>

        <h3>Repaired Code</h3>
        <pre>${escapeHtml(documentData.fixed_code)}</pre>

        <h3>Explanation</h3>
        ${formatExplanation(documentData.explanation)}

    `;

    docPanel.classList.remove('hidden');
}


function splitRepairOutput(text) {
    let fixedCode = text;
    let explanation = "";

    if (!text) {
        return { fixedCode: "", explanation: "" };
    }

    const markers = [
        "Explanation:",
        "EXPLANATION:",
        "\nExplanation",
        "\nEXPLANATION"
    ];

    for (const marker of markers) {
        if (text.includes(marker)) {
            const parts = text.split(marker);
            fixedCode = parts[0].trim();
            explanation = parts.slice(1).join(marker).trim();
            break;
        }
    }

    return { fixedCode, explanation };
}

function formatExplanation(text) {
    if (!text) return "<p>No explanation provided.</p>";

    // Split numbered explanations: "1. ... 2. ... 3. ..."
    const points = text
        .replace(/\n/g, " ")
        .split(/\s*\d+\.\s+/)
        .filter(p => p.trim().length > 0);

    // If no numbered structure detected, return paragraph
    if (points.length === 1) {
        return `<p>${escapeHtml(text)}</p>`;
    }

    // Convert to bullet list
    return `
        <ul>
            ${points.map(p => `<li>${escapeHtml(p.trim())}</li>`).join("")}
        </ul>
    `;
}



// ===================================
// DOWNLOAD MARKDOWN (NO AI)
// ===================================
function downloadMarkdown() {
    if (!documentData) return;

    const content = `
# Code Repair Documentation

## Original Buggy Code
\`\`\`
${documentData.buggy_code}
\`\`\`

## Repaired Code
\`\`\`
${documentData.fixed_code}
\`\`\`

## Explanation
${documentData.explanation}
    `.trim();

    const blob = new Blob([content], { type: 'text/markdown' });
    triggerDownload(blob, 'documentation.md');
}

// ===================================
// DOWNLOAD PDF (NO AI)
// ===================================
async function downloadPDF() {
    if (!documentData) {
        alert('Repair code first.');
        return;
    }

    showLoading(true);

    try {
        const response = await fetch(`${API_BASE_URL}/api/export/pdf`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(documentData)
        });

        const blob = await response.blob();
        triggerDownload(blob, 'documentation.pdf');

    } catch (error) {
        alert('PDF generation failed.');
    } finally {
        showLoading(false);
    }
}

// ============================
// HELPERS
// ============================
function triggerDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
}

function escapeHtml(text) {
    if (!text) return "";
    return text
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;");
}


function showLoading(show) {
    loadingOverlay.classList.toggle('hidden', !show);
}

// SAMPLE INPUT
window.addEventListener('load', () => {
    inputCode.value = `int[] scores = {95, 88, 70, 100};
for (int i = 0; i <= scores.length; i++) {
    System.out.println("Score: " + scores[i]);
}`;
});
