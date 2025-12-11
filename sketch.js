let video;
let model;
let maxPredictions;
let modelLoaded = false;

const animals = ["deer", "cat", "dog", "snake", "elephant", "flower", "rabbit", "horse", "fish", "bird"];
let gestureCombination = [];
let maxCombinationLength = 2;
let lastDetectionTime = {};
let detectionCooldown = 2000;

const animalMap = {
  "Bird": "bird",
  "Cat": "cat",
  "Deer": "deer",
  "Dog": "dog",
  "Elephant": "elephant",
  "Fish": "fish",
  "Horse": "horse",
  "Rabbit": "rabbit",
  "Snake": "snake",
  "Flower": "flower"
};

const popup = document.getElementById("popup");
const closeBtn = document.getElementById("close");
const postTitle = document.getElementById("post-title");
const postBody = document.getElementById("post-body");
const postImages = document.getElementById("post-images");

let lastDetection = 0;
let detectionInterval = 500;

async function preload() {
  const modelURL = 'dream_model/model.json';
  const metadataURL = 'dream_model/metadata.json';
  
  try {
    model = await tmImage.load(modelURL, metadataURL);
    maxPredictions = model.getTotalClasses();
    modelLoaded = true;
  } catch (error) {
    modelLoaded = false;
    alert("Failed to load gesture detection model. Please ensure dream_model folder exists.");
  }
}

function setup() {
  background('#000032');
  const canvas = createCanvas(width, height);
  canvas.parent("sketch-canvas");

  video = createCapture(VIDEO);
  video.size(400, 300);
  
  video.elt.style.filter = 'grayscale(100%) contrast(150%)';
  video.elt.style.transform = 'scaleX(-1)';
  
  detectionStartTime = millis();
}

function draw() {
  image(video, 0, 0);

  if (!modelLoaded) {
    push();
    fill(255, 165, 0);
    textAlign(CENTER);
    textSize(16);
    text("Loading gesture detection model...", width / 2, height / 2);
    pop();
    return;
  }

  if (detectionStartTime && millis() - detectionStartTime < 2000) {
    return;
  }

  if (millis() - lastDetection > detectionInterval) {
    detectGesture();
    lastDetection = millis();
  }
  
  drawGestureIndicator();
}

function drawGestureIndicator() {
  push();
  fill(255, 255, 255, 100);
  stroke(255, 255, 255, 200);
  strokeWeight(2);
  
  const indicatorY = height - 80;
  const indicatorX = 20;
  
  rect(indicatorX - 10, indicatorY - 20, 200, 60, 10);
  
  fill(255);
  textAlign(LEFT);
  textSize(14);
  text("Detected Animals:", indicatorX, indicatorY - 5);
  
  textSize(12);
  if (gestureCombination.length === 0) {
    fill(200, 200, 200);
    text("Make gestures to detect animals...", indicatorX, indicatorY + 15);
  } else {
    fill(255, 255, 0);
    text(gestureCombination.join(" + "), indicatorX, indicatorY + 15);
  }
  
  if (gestureCombination.length === maxCombinationLength) {
    fill(0, 255, 0);
    text("Ready to generate dream!", indicatorX, indicatorY + 35);
  } else if (gestureCombination.length > 0) {
    fill(255, 165, 0);
    text(`Need ${maxCombinationLength - gestureCombination.length} more`, indicatorX, indicatorY + 35);
  }
  
  pop();
}

async function detectGesture() {
  if (!model || !modelLoaded || !video || popupOpen) {
    return;
  }
  
  try {
    const prediction = await model.predict(video.elt);
    
    let maxConfidence = 0;
    let predictedClass = null;
    
    for (let i = 0; i < maxPredictions; i++) {
      const classPrediction = prediction[i];
      if (classPrediction.probability > maxConfidence) {
        maxConfidence = classPrediction.probability;
        predictedClass = classPrediction.className;
      }
    }
    
    const confidenceThreshold = 0.75;
    
    if (maxConfidence > confidenceThreshold && predictedClass) {
      const animal = animalMap[predictedClass];
      if (animal) {
        addAnimalToCombination(animal);
      }
    }
  } catch (error) {
    console.error("Error during gesture detection:", error);
  }
}

let detectionStartTime = null;
let waitingForFirstGesture = true;
let showingMakingStoryMessage = false;
let popupOpen = false;

function addAnimalToCombination(animal) {
  const currentTime = Date.now();
  
  if (lastDetectionTime[animal] && (currentTime - lastDetectionTime[animal]) < detectionCooldown) {
    return;
  }
  
  if (!gestureCombination.includes(animal) && gestureCombination.length < maxCombinationLength) {
    gestureCombination.push(animal);
    lastDetectionTime[animal] = currentTime;
    
    if (gestureCombination.length === 1 && waitingForFirstGesture) {
      waitingForFirstGesture = false;
      showFirstGestureDetected(animal);
    } else if (gestureCombination.length === maxCombinationLength && !showingMakingStoryMessage) {
      showingMakingStoryMessage = true;
      showMakingStoryMessage();
    }
  }
}

async function showFirstGestureDetected(animal) {
  postTitle.textContent = `Detected: ${animal.charAt(0).toUpperCase() + animal.slice(1)}`;
  postBody.textContent = "Please show a second gesture...";
  postImages.innerHTML = "";
  popup.style.display = "flex";
}

async function showMakingStoryMessage() {
  const animal1 = gestureCombination[0];
  const animal2 = gestureCombination[1];
  postTitle.textContent = `Detected: ${animal1.charAt(0).toUpperCase() + animal1.slice(1)} + ${animal2.charAt(0).toUpperCase() + animal2.slice(1)}`;
  postBody.textContent = `Making you a bedtime story with ${animal1.charAt(0).toUpperCase() + animal1.slice(1)} + ${animal2.charAt(0).toUpperCase() + animal2.slice(1)}...`;
  postImages.innerHTML = "";
  popupOpen = true;
  
  setTimeout(() => {
    generateStory();
  }, 2000);
}

async function generateStory() {
  if (gestureCombination.length !== maxCombinationLength) {
    return;
  }
  
  const animal1 = gestureCombination[0];
  const animal2 = gestureCombination[1];

  try {
    const res = await fetch('http://localhost:5001/generate_story', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ animal1: animal1, animal2: animal2 })
    });
    
    if (!res.ok) {
      throw new Error(`API returned status ${res.status}`);
    }
    
    const data = await res.json();
    
    if (data.error) {
      throw new Error(data.error);
    }
    
    postTitle.textContent = `Bedtime Story: The ${animal1.charAt(0).toUpperCase() + animal1.slice(1)} and ${animal2.charAt(0).toUpperCase() + animal2.slice(1)} Dream`;
    postBody.textContent = data.story;
    postImages.innerHTML = "";
    popupOpen = true;
  } catch (err) {
    console.error("Failed to generate story:", err);
    try {
      const res1 = await fetch(`dreams_${animal1}_posts.json`);
      const res2 = await fetch(`dreams_${animal2}_posts.json`);
      const posts1 = await res1.json();
      const posts2 = await res2.json();
      
      const post1 = posts1[Math.floor(Math.random() * posts1.length)];
      const post2 = posts2[Math.floor(Math.random() * posts2.length)];
      
      const transitions = [
        "Then suddenly, the dream shifted...",
        "As the dream continued, everything changed...",
        "But then something unexpected happened..."
      ];
      
      const text1 = (post1.body || post1.title || '').split('. ').slice(0, 3).join('. ');
      const text2 = (post2.body || post2.title || '').split('. ').slice(0, 3).join('. ');
      const transition = transitions[Math.floor(Math.random() * transitions.length)];
      
      const generatedStory = `${text1}. ${transition} ${text2}.`;
      
      postTitle.textContent = `Bedtime Story: The ${animal1.charAt(0).toUpperCase() + animal1.slice(1)} and ${animal2.charAt(0).toUpperCase() + animal2.slice(1)} Dream`;
      postBody.textContent = generatedStory;
      postImages.innerHTML = "";
      popupOpen = true;
    } catch (fallbackErr) {
      console.error("Fallback also failed:", fallbackErr);
      postTitle.textContent = "Error";
      postBody.textContent = `Failed to generate story. API server may not be running. Start it with: python story_generator_api.py`;
      popupOpen = true;
    }
  }
}

function clearGestureCombination() {
  gestureCombination = [];
  lastDetectionTime = {};
  waitingForFirstGesture = true;
  showingMakingStoryMessage = false;
  popupOpen = false;
  detectionStartTime = millis();
}

closeBtn.onclick = () => { 
  popup.style.display = "none"; 
  clearGestureCombination(); 
};

window.onclick = e => { 
  if (e.target == popup) { 
    popup.style.display = "none"; 
    clearGestureCombination(); 
  } 
};
