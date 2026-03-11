from gpiozero import LEDBoard
from time import sleep

# Define the LEDs as a group using BCM numbers:
# Pin 33 (GPIO 13), Pin 35 (GPIO 19), Pin 37 (GPIO 26)
leds = LEDBoard(13, 19, 26)

print("Starting sequence... Press Ctrl+C to stop.")

try:
    while True:
        # Turn them all on
        leds.on()
        print("LEDs ON")
        sleep(1)
        
        # Turn them all off
        leds.off()
        print("LEDs OFF")
        sleep(1)
        
        # Fun extra: Blink them in sequence
        for led in leds:
            led.on()
            sleep(0.2)
            led.off()

except KeyboardInterrupt:
    leds.off()
    print("GPIO Cleaned up. Goodbye!")