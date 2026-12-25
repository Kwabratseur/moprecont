/* What hot water, ventilation, cooling and blinds did, for every page that shows it.
   DEVICE_ANSWERS(T): [device, key, name, unit, decimals, now]; T(english, dutch) gives the words, now marks a value of this moment.
   DEVICE_ROWS(T, a, b, moment): the lines to show for the devices of two houses {device: {key: value}}; moment also gives the values of now. */
(() => {
  const list = T => [
    ["dhw", "kwh_cum", T("Hot water, electricity", "Warm water, stroom"), "kWh", 1], ["dhw", "tank_c", T("Hot water, tank now", "Warm water, vat nu"), "°C", 1, true],
    ["dhw", "shower_min_cum", T("Showers", "Douchen"), "min", 0], ["dhw", "cool_shower_min_cum", T("Showers under 38 °C", "Douchen onder 38 °C"), "min", 0],
    ["ventilation", "kwh_cum", T("Fan, electricity", "Ventilator, stroom"), "kWh", 1], ["ventilation", "fan_pct", T("Fan now", "Ventilator nu"), "%", 0, true],
    ["ventilation", "co2_ppm", T("CO₂ now", "CO₂ nu"), "ppm", 0, true], ["ventilation", "co2_high_h_cum", T("Time above the CO₂ limit", "Tijd boven de CO₂-grens"), T("h", "uur"), 1],
    ["cooling", "kwh_cum", T("Cooling, electricity", "Koelen, stroom"), "kWh", 1], ["cooling", "drops_h_cum", T("Cooling with water so cold that pipes can drip", "Koelen met water dat zo koud is dat leidingen kunnen druppelen"), T("h", "uur"), 1],
    ["cooling", "over_25c_kh_cum", T("Warmer than 25 °C", "Warmer dan 25 °C"), "K·h", 0],
    ["blinds", "position", T("Blinds now", "Zonwering nu"), T("% open", "% open"), 0, true], ["blinds", "over_25c_kh_cum", T("Warmer than 25 °C", "Warmer dan 25 °C"), "K·h", 0]];
  window.DEVICE_ANSWERS = list;
  window.DEVICE_ROWS = (T, a, b, moment) => !a || !b ? [] : list(T).filter(([device, key, , , , now]) => (moment || !now) && b[device] && b[device][key] != null
    && !(device === "blinds" && key === "over_25c_kh_cum" && b.cooling)).map(([device, key, name, unit, digits]) => ({ name, unit, digits, a: a[device] ? a[device][key] : null, b: b[device][key] }));
})();
