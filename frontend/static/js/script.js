
// ==========================================
// 1. ELEMENTS AND GLOBAL VARIABLES
// ==========================================

const input = document.getElementById('image');
const drop = document.getElementById('drop');
const preview = document.getElementById('preview');
const analyze = document.getElementById('analyze');
const errorBox = document.getElementById('error');

let file = null;
let url = null;


// ==========================================
// 2. ERROR HANDLING
// ==========================================

function error(msg) {
    errorBox.textContent = msg;
    errorBox.hidden = false;
}

function clearError() {
    errorBox.hidden = true;
    errorBox.textContent = '';
}


// ==========================================
// 3. IMAGE UPLOAD AND PREVIEW
// ==========================================

function choose(f) {

    clearError();

    if (!f) return;

    if (!['image/jpeg', 'image/png', 'image/webp'].includes(f.type)) {
        error('Choose a JPG, PNG or WEBP image.');
        return;
    }

    if (f.size > 10 * 1024 * 1024) {
        error('Image must be smaller than 10 MB.');
        return;
    }

    file = f;
    // Allow selecting the same image again from Upload & Check Another.
    input.value = '';

    // Revoke previous image URL
    if (url) {
        URL.revokeObjectURL(url);
    }

    // Create URL for uploaded image
    url = URL.createObjectURL(f);

    // Show the selected image in the Analysis Result panel.
    // The small upload-area preview is intentionally kept hidden.
    preview.hidden = true;
    preview.removeAttribute('src');

    const resultLeaf = document.getElementById('result-leaf');
    if (resultLeaf) {
        resultLeaf.src = url;
    }

    // Show the image panel immediately, before analysis starts.
    document.getElementById('empty').hidden = true;
    document.getElementById('loading').hidden = true;
    document.getElementById('result').hidden = false;

    const resultLayout = document.querySelector('.result-layout');
    const resultDetails = document.querySelector('.result-details');
    if (resultLayout) resultLayout.classList.add('image-only');
    if (resultDetails) resultDetails.hidden = true;

    // Update upload placeholder
    const placeholder = document.getElementById('placeholder');

    placeholder.hidden = false;

    placeholder.querySelector('h4').textContent =
        'Image selected successfully';

    placeholder.querySelector('p').textContent =
        'Your leaf image is ready for analysis';

    placeholder.querySelector('.file-types').textContent =
        'READY TO ANALYZE';

    // Show selected filename
    document.getElementById('file-row').hidden = false;

    document.getElementById('filename').textContent = f.name;

    analyze.disabled = false;

    // Clear previous analysis and keep the newly selected image visible.
    document.getElementById('preventive-measures').hidden = true;
    document.getElementById('top-predictions').replaceChildren();
    document.getElementById('condition').textContent = '';
    document.getElementById('predicted').textContent = '';
    document.getElementById('score').textContent = '';
    document.getElementById('bar').style.width = '0%';
    document.getElementById('note').textContent = '';
}


// ==========================================
// 4. FILE INPUT EVENT
// ==========================================

input.addEventListener('change', e => {
    choose(e.target.files[0]);
});

// Button below the Analysis Result image opens the same file picker.
const uploadAnother = document.getElementById('upload-another');
if (uploadAnother) {
    uploadAnother.addEventListener('click', () => {
        input.click();
    });
}


// ==========================================
// 5. REMOVE UPLOADED IMAGE
// ==========================================

document.getElementById('remove').addEventListener('click', () => {

    file = null;
    input.value = '';

    if (url) {
        URL.revokeObjectURL(url);
        url = null;
    }

    preview.hidden = true;
    preview.removeAttribute('src');

    const placeholder = document.getElementById('placeholder');

    placeholder.hidden = false;

    placeholder.querySelector('h4').textContent =
        'Drop your leaf image here';

    placeholder.querySelector('p').innerHTML =
        'or <strong>browse files</strong> from your device';

    placeholder.querySelector('.file-types').innerHTML =
        'JPG · PNG · WEBP <i></i> MAX 10 MB';

    document.getElementById('file-row').hidden = true;

    const resultLeaf = document.getElementById('result-leaf');

    if (resultLeaf) {
        resultLeaf.src =
            '/static/images/leaf-health-sample.png';
    }

    document.getElementById('empty').hidden = false;
    document.getElementById('result').hidden = true;
    document.getElementById('loading').hidden = true;

    const resultLayout = document.querySelector('.result-layout');
    const resultDetails = document.querySelector('.result-details');
    if (resultLayout) resultLayout.classList.remove('image-only');
    if (resultDetails) resultDetails.hidden = false;

    document.getElementById('top-predictions').replaceChildren();
    document.getElementById('condition').textContent = '';
    document.getElementById('predicted').textContent = '';
    document.getElementById('score').textContent = '';
    document.getElementById('bar').style.width = '0%';
    document.getElementById('note').textContent = '';
    document.getElementById('preventive-measures').hidden = true;

    analyze.disabled = true;

    clearError();
});


// ==========================================
// 6. DRAG AND DROP
// ==========================================

['dragover', 'dragenter'].forEach(ev => {

    drop.addEventListener(ev, e => {

        e.preventDefault();

        drop.classList.add('over');

    });

});

['dragleave', 'drop'].forEach(ev => {

    drop.addEventListener(ev, e => {

        e.preventDefault();

        drop.classList.remove('over');

    });

});

drop.addEventListener('drop', e => {

    choose(e.dataTransfer.files[0]);

});


// ==========================================
// 7. MODEL STATUS
// ==========================================

async function status() {

    const el = document.getElementById('model-status');

    try {

        const r = await fetch('/api/status');

        const d = await r.json();

        el.textContent = d.model_ready
            ? `Model ready · ${String(d.device || 'cpu').toUpperCase()} · ${d.num_classes} classes`
            : 'Model not trained';

        el.className = d.model_ready
            ? 'ready'
            : 'offline';

    } catch {

        el.textContent = 'Backend unavailable';

        el.className = 'offline';

    }

}


// ==========================================
// 8. TOP PREDICTIONS
// HIGHEST SCORE GREEN HIGHLIGHT
// ==========================================

function renderTopPredictions(predictions) {

    // IMPORTANT:
    // Use top-predictions, NOT top.
    // "top" belongs to the complete webpage.

    const topContainer =
        document.getElementById('top-predictions');

    if (!topContainer) return;

    topContainer.replaceChildren();

    if (!predictions || predictions.length === 0) {

        topContainer.textContent = 'No predictions available.';

        return;

    }

    const highestScore = Math.max(
        ...predictions.map(p => Number(p.score) || 0)
    );

    predictions.forEach((prediction, index) => {

        const score = Number(prediction.score) || 0;

        const isHighest = score === highestScore;

        const row = document.createElement('div');

        row.className = isHighest
            ? 'prediction-item highest-match'
            : 'prediction-item low-match';

        // Prediction heading
        const header = document.createElement('div');

        header.className = 'prediction-header';

        const name = document.createElement('span');

        name.className = 'prediction-name';

        name.textContent =
            `${index + 1}. ${prediction.class_name.replaceAll('___', ' – ').replaceAll('_', ' ')}`;

        const scoreText = document.createElement('strong');

        scoreText.className = 'prediction-score';

        scoreText.textContent = score.toFixed(2) + '%';

        header.append(name, scoreText);

        // Highest / lower match label
        const statusLabel = document.createElement('div');

        statusLabel.className = 'prediction-status';

        const badge = document.createElement('span');

        if (isHighest) {

            badge.className = 'highest-badge';

            badge.textContent = '★ Highest Match';

        } else {

            badge.className = 'low-badge';

            badge.textContent = 'Lower Match';

        }

        statusLabel.appendChild(badge);

        // Progress bar
        const progress = document.createElement('div');

        progress.className = 'prediction-progress';

        const progressFill = document.createElement('div');

        progressFill.className = 'prediction-progress-fill';

        progressFill.style.width =
            Math.max(0, Math.min(100, score)) + '%';

        progress.appendChild(progressFill);

        row.append(header, statusLabel, progress);

        topContainer.appendChild(row);

    });

}


// ==========================================
// 9. PREVENTIVE GUIDANCE
// ==========================================

function getPreventiveGuidance(className, status) {

    const name = className.toLowerCase()
        .replaceAll('___', ' ')
        .replaceAll('_', ' ');

    if (status === 'healthy' || name.includes('healthy')) {

        return {

            title: 'Keep your plant healthy',

            intro:
                'No disease was identified by the model in this image. Continue routine monitoring and good crop hygiene.',

            items: [

                [
                    'Inspect leaves regularly',
                    'Check both sides of leaves for new spots, discoloration or unusual growth.'
                ],

                [
                    'Water carefully',
                    'Prefer watering near the soil and avoid keeping foliage wet for long periods.'
                ],

                [
                    'Maintain airflow',
                    'Follow suitable plant spacing and remove weeds or debris around plants.'
                ],

                [
                    'Use clean tools',
                    'Clean tools between plants and remove fallen or severely damaged plant material.'
                ]

            ]

        };

    }

    let items = [

        [
            'Remove affected material',
            'Remove severely affected leaves where appropriate and dispose of them away from healthy plants.'
        ],

        [
            'Keep foliage dry',
            'Avoid overhead watering where possible; water near the soil, preferably early in the day.'
        ],

        [
            'Improve airflow',
            'Maintain suitable spacing and control weeds to reduce prolonged leaf wetness.'
        ],

        [
            'Monitor nearby plants',
            'Inspect surrounding plants regularly and track whether symptoms are spreading.'
        ]

    ];

    if (name.includes('early blight') || name.includes('late blight')) {

        items.unshift([
            'Reduce disease carry-over',
            'Remove infected plant debris and avoid leaving affected crop material in the field.'
        ]);

    }

    else if (name.includes('bacterial')) {

        items.unshift([
            'Reduce plant-to-plant spread',
            'Avoid handling wet plants and disinfect pruning tools between plants.'
        ]);

    }

    else if (name.includes('mosaic') || name.includes('virus')) {

        items.unshift([
            'Limit possible transmission',
            'Remove suspicious plants as advised locally and manage insect vectors with integrated pest-management guidance.'
        ]);

    }

    else if (name.includes('rust')) {

        items.unshift([
            'Watch for recurring pustules',
            'Check nearby leaves and remove heavily affected foliage where practical.'
        ]);

    }

    return {

        title: 'Recommended preventive measures',

        intro:
            `The model predicted "${className.replaceAll('___', ' – ').replaceAll('_', ' ')}". These general steps can help reduce disease spread; confirm the diagnosis before treatment.`,

        items

    };

}


// ==========================================
// 10. DISPLAY PREVENTIVE GUIDANCE
// ==========================================

function renderPreventiveGuidance(className, status) {

    const guidance =
        getPreventiveGuidance(className, status);

    document.getElementById('measures-title').textContent =
        guidance.title;

    document.getElementById('measures-intro').textContent =
        guidance.intro;

    const list =
        document.getElementById('measures-list');

    list.replaceChildren();

    guidance.items.forEach(([heading, detail]) => {

        const li = document.createElement('li');

        const mark = document.createElement('span');

        mark.className = 'measure-check';

        mark.textContent = '✓';

        const body = document.createElement('div');

        const strong = document.createElement('strong');

        strong.textContent = heading;

        const p = document.createElement('p');

        p.textContent = detail;

        body.append(strong, p);

        li.append(mark, body);

        list.append(li);

    });

    document.getElementById('preventive-measures').hidden = false;

}


// ==========================================
// 11. IMAGE ANALYSIS
// ==========================================

analyze.addEventListener('click', async () => {

    if (!file) return;

    clearError();

    document.getElementById('empty').hidden = true;

    document.getElementById('result').hidden = false;

    document.getElementById('loading').hidden = false;

    const resultLayout = document.querySelector('.result-layout');
    const resultDetails = document.querySelector('.result-details');
    if (resultLayout) resultLayout.classList.add('image-only');
    if (resultDetails) resultDetails.hidden = true;

    document.getElementById('preventive-measures').hidden = true;

    analyze.disabled = true;

    try {

        const fd = new FormData();

        fd.append('image', file);

        const r = await fetch('/api/predict', {

            method: 'POST',

            body: fd

        });

        const d = await r.json();

        if (!r.ok) {

            throw new Error(d.error || 'Prediction failed');

        }

        // Show result section
        document.getElementById('loading').hidden = true;

        document.getElementById('result').hidden = false;

        const resultLayout = document.querySelector('.result-layout');
        const resultDetails = document.querySelector('.result-details');
        if (resultLayout) resultLayout.classList.remove('image-only');
        if (resultDetails) resultDetails.hidden = false;

        // IMPORTANT:
        // Set the actual uploaded image again.
        // This prevents the sample image from appearing.

        const resultLeaf =
            document.getElementById('result-leaf');

        if (resultLeaf && url) {

            resultLeaf.src = url;

        }

        // Condition
        const c =
            document.getElementById('condition');

        c.textContent = d.condition;

        c.className = 'condition ' + d.status;

        // Predicted class
        document.getElementById('predicted').textContent =
            d.predicted_class
                .replaceAll('___', ' – ')
                .replaceAll('_', ' ');

        // Model score
        const modelScore = Number(d.score) || 0;

        document.getElementById('score').textContent =
            modelScore.toFixed(2) + '%';

        document.getElementById('bar').style.width =
            Math.max(0, Math.min(100, modelScore)) + '%';

        // Top predictions with automatic highest highlight
        renderTopPredictions(d.top_predictions);

        // Result note
        document.getElementById('note').textContent =
            d.note || '';

        // Preventive measures
        renderPreventiveGuidance(
            d.predicted_class,
            d.status
        );

    }

    catch (e) {

        document.getElementById('loading').hidden = true;

        document.getElementById('empty').hidden = true;
        document.getElementById('result').hidden = false;

        const resultLayout = document.querySelector('.result-layout');
        const resultDetails = document.querySelector('.result-details');
        if (resultLayout) resultLayout.classList.add('image-only');
        if (resultDetails) resultDetails.hidden = true;

        error(e.message);

    }

    finally {

        document.getElementById('loading').hidden = true;

        analyze.disabled = !file;

    }

});


// ==========================================
// 12. INITIALIZE MODEL STATUS
// ==========================================

status();
