// DOM Elements
const video = document.getElementById('video');
const videoContainer = document.getElementById('video-container');
const statusMessage = document.getElementById('status-message');
const modeRecognizeBtn = document.getElementById('mode-recognize');
const modeRegisterBtn = document.getElementById('mode-register');
const registrationPanel = document.getElementById('registration-panel');
const nameInput = document.getElementById('name-input');
const registerBtn = document.getElementById('register-btn');
const registerStatus = document.getElementById('register-status');
const dbCountSpan = document.getElementById('db-count');
const clearDbBtn = document.getElementById('clear-db-btn');

let canvas;
let labeledFaceDescriptors = [];
let faceMatcher;
let currentMode = 'recognize'; // 'recognize' or 'register'
let isModelsLoaded = false;

// Initialization
async function init() {
    updateDbCount();
    await loadModels();
    await startVideo();
    loadFaceDatabase();
}

async function loadModels() {
    try {
        statusMessage.innerText = 'Loading AI Models...';
        await Promise.all([
            faceapi.nets.ssdMobilenetv1.loadFromUri('/models'),
            faceapi.nets.faceLandmark68Net.loadFromUri('/models'),
            faceapi.nets.faceRecognitionNet.loadFromUri('/models')
        ]);
        isModelsLoaded = true;
        statusMessage.style.opacity = '0';
        setTimeout(() => statusMessage.style.display = 'none', 300);
    } catch (err) {
        console.error("Error loading models:", err);
        statusMessage.innerText = 'Error loading models. Check console.';
    }
}

async function startVideo() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: {} });
        video.srcObject = stream;
    } catch (err) {
        console.error("Error accessing webcam:", err);
        statusMessage.innerText = 'Webcam access denied or unavailable.';
        statusMessage.style.display = 'block';
        statusMessage.style.opacity = '1';
    }
}

// Database Operations (LocalStorage)
function getSavedFaces() {
    const saved = localStorage.getItem('faceDatabase');
    return saved ? JSON.parse(saved) : [];
}

function saveFaces(data) {
    localStorage.setItem('faceDatabase', JSON.stringify(data));
    updateDbCount();
}

function updateDbCount() {
    const savedFaces = getSavedFaces();
    dbCountSpan.innerText = savedFaces.length;
    
    const listContainer = document.getElementById('registered-list');
    if (listContainer) {
        listContainer.innerHTML = '';
        savedFaces.forEach(face => {
            const badge = document.createElement('span');
            badge.className = 'registered-badge';
            
            const nameText = document.createElement('span');
            nameText.innerText = face.label;
            
            const deleteBtn = document.createElement('span');
            deleteBtn.className = 'delete-badge-btn';
            deleteBtn.innerHTML = '&times;';
            deleteBtn.title = `Delete ${face.label}`;
            
            deleteBtn.addEventListener('click', () => {
                if (confirm(`Are you sure you want to delete ${face.label}?`)) {
                    deleteFace(face.label);
                }
            });
            
            badge.appendChild(nameText);
            badge.appendChild(deleteBtn);
            listContainer.appendChild(badge);
        });
    }
}

function deleteFace(label) {
    let savedData = getSavedFaces();
    savedData = savedData.filter(entry => entry.label !== label);
    saveFaces(savedData);
    loadFaceDatabase();
}

function loadFaceDatabase() {
    const savedData = getSavedFaces();
    labeledFaceDescriptors = savedData.map(entry => {
        const descriptors = entry.descriptors.map(desc => new Float32Array(Object.values(desc)));
        return new faceapi.LabeledFaceDescriptors(entry.label, descriptors);
    });

    if (labeledFaceDescriptors.length > 0) {
        // threshold 0.45 is stricter to prevent false positives (default was 0.6)
        faceMatcher = new faceapi.FaceMatcher(labeledFaceDescriptors, 0.45);
    } else {
        faceMatcher = null;
    }
}

// Event Listeners
video.addEventListener('play', () => {
    canvas = faceapi.createCanvasFromMedia(video);
    videoContainer.append(canvas);
    
    const displaySize = { width: video.width, height: video.height };
    faceapi.matchDimensions(canvas, displaySize);

    setInterval(async () => {
        if (!isModelsLoaded) return;

        const detections = await faceapi.detectAllFaces(video).withFaceLandmarks().withFaceDescriptors();
        const resizedDetections = faceapi.resizeResults(detections, displaySize);
        
        canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);

        if (currentMode === 'recognize') {
            resizedDetections.forEach(detection => {
                const box = detection.detection.box;
                
                // Flip the box horizontally because the video is mirrored in CSS
                const flippedBox = {
                    x: displaySize.width - (box.x + box.width),
                    y: box.y,
                    width: box.width,
                    height: box.height
                };

                let text = "Unregistered";
                let color = "red";
                
                if (faceMatcher) {
                    const bestMatch = faceMatcher.findBestMatch(detection.descriptor);
                    if (bestMatch.label !== 'unknown' && bestMatch.distance < 0.45) {
                        const confidence = Math.max(0, Math.min(100, Math.round((1 - bestMatch.distance) * 100)));
                        text = `${bestMatch.label} (${confidence}%)`;
                        color = "#10b981"; // Success green
                    }
                }

                const drawBox = new faceapi.draw.DrawBox(flippedBox, { 
                    label: text, 
                    boxColor: color,
                    lineWidth: 2
                });
                drawBox.draw(canvas);
            });
        } else {
            // Registration mode - draw default boxes but flipped manually
            resizedDetections.forEach(detection => {
                const box = detection.detection.box;
                const flippedBox = {
                    x: displaySize.width - (box.x + box.width),
                    y: box.y,
                    width: box.width,
                    height: box.height
                };
                const drawBox = new faceapi.draw.DrawBox(flippedBox, { 
                    label: 'Detecting...', 
                    boxColor: 'blue',
                    lineWidth: 2
                });
                drawBox.draw(canvas);
            });
        }
    }, 100);
});

// Mode Switching
modeRecognizeBtn.addEventListener('click', () => {
    currentMode = 'recognize';
    modeRecognizeBtn.classList.add('active');
    modeRegisterBtn.classList.remove('active');
    registrationPanel.classList.add('hidden');
    registerStatus.innerText = '';
});

modeRegisterBtn.addEventListener('click', () => {
    currentMode = 'register';
    modeRegisterBtn.classList.add('active');
    modeRecognizeBtn.classList.remove('active');
    registrationPanel.classList.remove('hidden');
});

// Registration Logic
registerBtn.addEventListener('click', async () => {
    const name = nameInput.value.trim();
    if (!name) {
        registerStatus.innerText = 'Please enter a name.';
        registerStatus.className = 'status-text error';
        return;
    }

    registerBtn.disabled = true;
    registerBtn.innerText = 'Scanning...';
    registerStatus.innerText = 'Please look directly at the camera...';
    registerStatus.className = 'status-text';

    try {
        // Detect single face for registration
        const detection = await faceapi.detectSingleFace(video).withFaceLandmarks().withFaceDescriptor();
        
        if (!detection) {
            registerStatus.innerText = 'No face detected. Try again.';
            registerStatus.className = 'status-text error';
            registerBtn.disabled = false;
            registerBtn.innerText = 'Scan & Save Face';
            return;
        }

        const descriptor = detection.descriptor;
        
        // Save to database
        const savedData = getSavedFaces();
        
        // 1. Check if the face is already registered visually
        if (faceMatcher) {
            const bestMatch = faceMatcher.findBestMatch(descriptor);
            if (bestMatch.label !== 'unknown' && bestMatch.distance < 0.45) {
                registerStatus.innerText = `This face is already registered as ${bestMatch.label}!`;
                registerStatus.className = 'status-text error';
                registerBtn.disabled = false;
                registerBtn.innerText = 'Scan & Save Face';
                return;
            }
        }
        
        // 2. Check if the name is already taken
        const existingIndex = savedData.findIndex(entry => entry.label.toLowerCase() === name.toLowerCase());
        if (existingIndex >= 0) {
            registerStatus.innerText = `The name "${name}" is already taken. Please use another.`;
            registerStatus.className = 'status-text error';
            registerBtn.disabled = false;
            registerBtn.innerText = 'Scan & Save Face';
            return;
        }

        // Create new entry
        savedData.push({
            label: name,
            descriptors: [Array.from(descriptor)]
        });

        saveFaces(savedData);
        loadFaceDatabase(); // Reload matcher

        registerStatus.innerText = `Successfully registered ${name}!`;
        registerStatus.className = 'status-text success';
        nameInput.value = '';
        
        // Switch back to recognition mode after 2 seconds
        setTimeout(() => {
            modeRecognizeBtn.click();
        }, 2000);

    } catch (err) {
        console.error("Registration error:", err);
        registerStatus.innerText = 'Error during registration.';
        registerStatus.className = 'status-text error';
    }

    registerBtn.disabled = false;
    registerBtn.innerText = 'Scan & Save Face';
});

// Clear Database
clearDbBtn.addEventListener('click', () => {
    if (confirm("Are you sure you want to delete all registered faces?")) {
        localStorage.removeItem('faceDatabase');
        labeledFaceDescriptors = [];
        faceMatcher = null;
        updateDbCount();
        alert("Database cleared.");
    }
});

// Start App
init();
