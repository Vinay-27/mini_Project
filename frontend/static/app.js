
const form = document.querySelector('#upload-form');
const input = document.querySelector('#image-input');
const status = document.querySelector('#status');
const result = document.querySelector('#result');
const resultImage = document.querySelector('#result-image');
const summary = document.querySelector('#summary');

// File selection elements
const uploadTitle = document.querySelector('#upload-title');
const fileName = document.querySelector('#file-name');
const dropzone = document.querySelector('#dropzone');


// ======================================
// 1. IMAGE FILE SELECTION
// ======================================

input.addEventListener('change', function () {

    const file = this.files[0];

    if (file) {

        // Validate file type
        const allowedTypes = [
            'image/jpeg',
            'image/png',
            'image/jpg'
        ];

        if (!allowedTypes.includes(file.type)) {

            status.textContent = 'Please select a JPG or PNG image.';

            input.value = '';

            return;
        }

        // Validate file size (10 MB)
        if (file.size > 10 * 1024 * 1024) {

            status.textContent = 'Image size must be below 10 MB.';

            input.value = '';

            return;
        }

        // Update upload UI
        uploadTitle.textContent = 'Image Selected Successfully';

        fileName.textContent = file.name;

        dropzone.classList.add('file-selected');

        status.textContent = '';

        result.classList.add('hidden');

    } else {

        uploadTitle.textContent = 'Choose an image';

        fileName.textContent = 'JPG, JPEG, or PNG up to 10 MB';

        dropzone.classList.remove('file-selected');

    }

});


// ======================================
// 2. IMAGE MASK DETECTION
// ======================================

form.addEventListener('submit', async e => {

    e.preventDefault();

    if (!input.files[0]) {

        status.textContent = 'Please choose an image first.';

        return;
    }

    status.textContent = 'Analyzing image...';

    result.classList.add('hidden');

    try {

        const r = await fetch('/api/predict', {
            method: 'POST',
            body: new FormData(form)
        });

        const d = await r.json();

        if (!r.ok) {
            throw Error(d.error || 'Prediction failed.');
        }

        // Display annotated image
        resultImage.src = d.image;

        // Display detection results
        summary.textContent = d.detections.length
            ? `${d.detections.length} face(s) detected · ${
                d.detections.map(
                    x => `${x.label} (${x.confidence}%)`
                ).join(' · ')
              }`
            : 'No faces detected in this image.';

        result.classList.remove('hidden');

        status.textContent = 'Analysis complete';

    } catch (err) {

        status.textContent = err.message;

    }

});
