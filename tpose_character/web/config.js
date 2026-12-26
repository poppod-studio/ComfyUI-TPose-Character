// Change a value and reload the page, no build needed.
window.GAME_CONFIG = {
  language: '',        // '' = language of the browser, 'en' or 'th'
  display: 'both',     // 'sprite', '3d' or 'both' (side by side: sprite left, 3D right)
  directions: 16,      // 16 or 8
  blend: false,        // true = fade between directions (can look doubled)
  showCollider: false, // true = show the capsule and the sprite card
  polygon: 'off',      // 'off', 'lines' = wireframe over the colours, 'clay' = wireframe without colours
  height: 1.7,         // height of the character in metres
  walkSpeed: 1.9,
  runSpeed: 4.6,
  jumpSpeed: 5.6,
  gravity: 15,
};
