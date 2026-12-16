const offsetHours = 8;
const offsetSeconds = offsetHours * 3600;
export const displayZone = `UTC+${offsetHours}`;

// Lightweight Charts uses UTC calendar boundaries for tick placement.
export function chartTime(utcSeconds) {
    return utcSeconds + offsetSeconds;
}

export function formatChartTime(seconds) {
    return new Date(seconds * 1000).toISOString().slice(0, 16).replace('T', ' ');
}

export function date(utcSeconds) {
    return formatChartTime(chartTime(utcSeconds));
}

export function signalTime(utcMilliseconds) {
    return new Date(utcMilliseconds + offsetSeconds * 1000).toISOString().slice(0, 23).replace('T', ' ');
}
