document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('prediction-form');
    const resultsContainer = document.getElementById('results');
    const addressInput = document.getElementById('address');
    const suggestionsEl = document.getElementById('address-suggestions');
    const neighbourhoodSelect = document.getElementById('closest_neighbourhood');
    const boroughSelect = document.getElementById('neighbourhood');
    const latitudeInput = document.getElementById('latitude');
    const longitudeInput = document.getElementById('longitude');

    let map;
    let marker;
    let neighborhoodCoords = {};
    let searchTimer;
    let searchToken = 0;

    function setCoordinates(lat, lng) {
        latitudeInput.value = Number(lat).toFixed(6);
        longitudeInput.value = Number(lng).toFixed(6);
    }

    function nearestNeighborhood(lat, lng) {
        let best = null;
        let bestDistance = Infinity;
        Object.entries(neighborhoodCoords).forEach(([name, coords]) => {
            const dLat = coords.lat - lat;
            const dLng = coords.lng - lng;
            const distance = dLat * dLat + dLng * dLng;
            if (distance < bestDistance) {
                bestDistance = distance;
                best = name;
            }
        });
        return best;
    }

    function selectNeighborhood(name) {
        if (!name || !neighborhoodCoords[name]) {
            return;
        }
        neighbourhoodSelect.value = name;
        const borough = neighborhoodCoords[name].borough;
        if (borough && Array.from(boroughSelect.options).some(option => option.value === borough)) {
            boroughSelect.value = borough;
        }
    }

    function hideSuggestions() {
        suggestionsEl.hidden = true;
        suggestionsEl.innerHTML = '';
    }

    function placeMarker(lat, lng, pan) {
        if (!map) {
            setCoordinates(lat, lng);
            return;
        }
        const latLng = [lat, lng];
        if (!marker) {
            marker = L.marker(latLng, { draggable: true }).addTo(map);
            marker.on('dragend', () => {
                const position = marker.getLatLng();
                setCoordinates(position.lat, position.lng);
                selectNeighborhood(nearestNeighborhood(position.lat, position.lng));
                reverseGeocode(position.lat, position.lng);
            });
        } else {
            marker.setLatLng(latLng);
        }
        if (pan) {
            map.setView(latLng, Math.max(map.getZoom(), 15));
        }
        setCoordinates(lat, lng);
    }

    function showSuggestions(results) {
        suggestionsEl.innerHTML = '';
        if (!results.length) {
            const empty = document.createElement('li');
            empty.className = 'suggestion-empty';
            empty.textContent = 'No matching addresses';
            suggestionsEl.appendChild(empty);
            suggestionsEl.hidden = false;
            return;
        }

        results.forEach(result => {
            const item = document.createElement('li');
            const button = document.createElement('button');
            button.type = 'button';
            button.textContent = result.label;
            button.addEventListener('click', () => {
                addressInput.value = result.label;
                hideSuggestions();
                placeMarker(result.lat, result.lng, true);
                selectNeighborhood(nearestNeighborhood(result.lat, result.lng));
            });
            item.appendChild(button);
            suggestionsEl.appendChild(item);
        });
        suggestionsEl.hidden = false;
    }

    async function geocode(query) {
        const response = await fetch('/api/geocode?q=' + encodeURIComponent(query));
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.message || 'Address search failed');
        }
        return data;
    }

    async function reverseGeocode(lat, lng) {
        try {
            const response = await fetch(
                `/api/reverse_geocode?lat=${encodeURIComponent(lat)}&lng=${encodeURIComponent(lng)}`
            );
            if (!response.ok) {
                return;
            }
            const data = await response.json();
            if (data.label) {
                addressInput.value = data.label;
            }
        } catch (error) {
            console.warn(error);
        }
    }

    function initMap() {
        if (typeof L === 'undefined') {
            return;
        }
        map = L.map('map', { scrollWheelZoom: false }).setView([40.7128, -74.006], 12);
        L.tileLayer('https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png', {
            attribution: '&copy; OpenStreetMap contributors &copy; CARTO',
            subdomains: 'abcd',
            maxZoom: 20
        }).addTo(map);
        map.on('click', (event) => {
            hideSuggestions();
            placeMarker(event.latlng.lat, event.latlng.lng, false);
            selectNeighborhood(nearestNeighborhood(event.latlng.lat, event.latlng.lng));
            reverseGeocode(event.latlng.lat, event.latlng.lng);
        });
    }

    initMap();

    fetch('/static/data/neighborhood_coords.json')
        .then(response => response.json())
        .then(data => {
            neighborhoodCoords = data;
        })
        .catch(error => console.warn('Could not load neighbourhood coordinates', error));

    addressInput.addEventListener('input', () => {
        latitudeInput.value = '';
        longitudeInput.value = '';
        const query = addressInput.value.trim();
        clearTimeout(searchTimer);
        if (query.length < 3) {
            hideSuggestions();
            return;
        }
        searchTimer = setTimeout(async () => {
            const token = ++searchToken;
            try {
                const results = await geocode(query);
                if (token !== searchToken) {
                    return;
                }
                showSuggestions(results);
            } catch (error) {
                if (token === searchToken) {
                    hideSuggestions();
                }
            }
        }, 700);
    });

    document.addEventListener('click', (event) => {
        if (!event.target.closest('.address-field')) {
            hideSuggestions();
        }
    });

    neighbourhoodSelect.addEventListener('change', () => {
        const coords = neighborhoodCoords[neighbourhoodSelect.value];
        if (!coords) {
            return;
        }
        placeMarker(coords.lat, coords.lng, true);
        if (coords.borough) {
            boroughSelect.value = coords.borough;
        }
    });

    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        const submitButton = form.querySelector('button[type="submit"]');
        const originalText = submitButton.textContent;
        submitButton.textContent = 'Predicting...';
        submitButton.disabled = true;

        try {
            if (!latitudeInput.value || !longitudeInput.value) {
                const query = addressInput.value.trim();
                if (query.length >= 3) {
                    try {
                        const results = await geocode(query);
                        if (results[0]) {
                            addressInput.value = results[0].label;
                            placeMarker(results[0].lat, results[0].lng, true);
                            selectNeighborhood(nearestNeighborhood(results[0].lat, results[0].lng));
                        }
                    } catch (error) {
                        console.warn(error);
                    }
                }
            }

            if (!latitudeInput.value || !longitudeInput.value) {
                const coords = neighborhoodCoords[neighbourhoodSelect.value];
                if (coords) {
                    placeMarker(coords.lat, coords.lng, true);
                }
            }

            const latitude = latitudeInput.value;
            const longitude = longitudeInput.value;
            if (!latitude || !longitude) {
                alert('Search for an address or choose a closest neighbourhood.');
                return;
            }

            const formData = {
                room_type: form.room_type.value,
                neighbourhood_cleansed: neighbourhoodSelect.value,
                property_type: form.property_type.value,
                host_is_superhost: form.host_is_superhost.checked ? 1 : 0,
                accommodates: parseInt(form.accommodates.value, 10),
                bathrooms: parseFloat(form.bathrooms.value),
                bedrooms: parseInt(form.bedrooms.value, 10),
                beds: parseInt(form.beds.value, 10),
                latitude: parseFloat(latitude),
                longitude: parseFloat(longitude),
                minimum_nights: parseInt(form.minimum_nights.value, 10),
                number_of_reviews: 25.94,
                review_scores_rating: 4.72,
                review_scores_cleanliness: 4.66,
                review_scores_value: 4.64,
                essential_amenities: document.querySelectorAll('input[name="essential_amenities"]:checked').length,
                safety_amenities: document.querySelectorAll('input[name="safety_amenities"]:checked').length,
                luxury_amenities: document.querySelectorAll('input[name="luxury_amenities"]:checked').length,
                outdoor_amenities: document.querySelectorAll('input[name="outdoor_amenities"]:checked').length
            };

            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(formData)
            });
            const data = await response.json();

            if (!response.ok || data.status !== 'success') {
                throw new Error(data.message || data.error || 'Failed to get prediction');
            }

            document.getElementById('rf-price').textContent = `$${data.prediction.toFixed(2)}`;
            resultsContainer.style.display = 'block';
            resultsContainer.scrollIntoView({ behavior: 'smooth' });
        } catch (error) {
            alert(error.message);
        } finally {
            submitButton.textContent = originalText;
            submitButton.disabled = false;
        }
    });
});
