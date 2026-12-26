const form = document.querySelector('#prediction-form');
const routeSelect = document.querySelector('#route');
const hourInput = document.querySelector('#departure_hour');
const hourOutput = document.querySelector('#hour-output');
const distanceValue = document.querySelector('#distance-value');
const rushBadge = document.querySelector('#rush-badge');
const resultContent = document.querySelector('#result-content');
const emptyState = document.querySelector('#empty-state');
const loadingState = document.querySelector('#loading-state');
const errorMessage = document.querySelector('#error-message');
const submitButton = form.querySelector('button[type="submit"]');

function isRushHour(hour) {
  return (hour >= 8 && hour <= 10) || (hour >= 16 && hour <= 19);
}

function updateTripDetails() {
  const hour = Number(hourInput.value);
  const selectedRoute = routeSelect.options[routeSelect.selectedIndex];
  const hour12 = hour % 12 || 12;
  const meridiem = hour < 12 ? 'AM' : 'PM';
  hourOutput.value = `${String(hour12).padStart(2, '0')}:00 ${meridiem}`;
  distanceValue.textContent = `${selectedRoute.dataset.distance} km`;
  rushBadge.classList.toggle('active', isRushHour(hour));
  const progress = ((hour - Number(hourInput.min)) / (Number(hourInput.max) - Number(hourInput.min))) * 100;
  hourInput.style.background = `linear-gradient(90deg, #2878c8 ${progress}%, #e5ecf3 ${progress}%)`;
}

function displayMetrics(metrics) {
  document.querySelector('#metric-mae').textContent = Number(metrics.mae).toFixed(2);
  document.querySelector('#metric-rmse').textContent = Number(metrics.rmse).toFixed(2);
  document.querySelector('#metric-r2').textContent = Number(metrics.r2).toFixed(3);
}

async function loadMetrics() {
  try {
    const response = await fetch('/metrics');
    const metrics = await response.json();
    if (!response.ok) throw new Error(metrics.error || 'Unable to load model metrics.');
    displayMetrics(metrics);
  } catch (error) {
    document.querySelector('#metrics-note').textContent = error.message;
  }
}

routeSelect.addEventListener('change', updateTripDetails);
hourInput.addEventListener('input', updateTripDetails);

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  errorMessage.hidden = true;
  emptyState.hidden = true;
  resultContent.hidden = true;
  loadingState.hidden = false;
  submitButton.disabled = true;

  const payload = {
    route: routeSelect.value,
    departure_hour: Number(hourInput.value),
    traffic: document.querySelector('#traffic').value,
    weather: document.querySelector('#weather').value,
    road: document.querySelector('#road').value,
    passenger_load: document.querySelector('#passenger_load').value,
  };

  try {
    const response = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'Prediction failed. Please try again.');
    document.querySelector('#estimated-time').textContent = result.estimated_time.toFixed(1);
    document.querySelector('#normal-time').textContent = `${result.normal_time.toFixed(1)} min`;
    document.querySelector('#delay-time').textContent = `+${result.delay.toFixed(1)} min`;
    document.querySelector('#result-route').textContent =
      `${payload.route} · ${result.distance_km} km${result.is_rush_hour ? ' · Rush hour' : ''}`;
    document.querySelector('#advisory-text').textContent = result.advisory;
    resultContent.hidden = false;
  } catch (error) {
    errorMessage.textContent = error.message;
    errorMessage.hidden = false;
  } finally {
    loadingState.hidden = true;
    submitButton.disabled = false;
  }
});

updateTripDetails();
loadMetrics();
