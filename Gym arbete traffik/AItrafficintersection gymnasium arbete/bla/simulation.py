import os
import random
import sys
import threading
import time

import pygame
import torch

from traffic_model import TrafficModel, predict_green_time, load_model, device

#Ladda modelen
MODEL_FILE = "traffic_model.pth"

if os.path.exists(MODEL_FILE):
    ml_model = load_model(MODEL_FILE)
    USE_ML = True
    print("[ML] Modell laddad — ML-styrning aktiv.")
else:
    ml_model = None
    USE_ML = False
    print("[ML] Ingen modell hittad. Kör 'python train_model.py' först.")
    print("[ML] Faller tillbaka på regelbaserad styrning.\n")




defaultGreen = {0: 10, 1: 10, 2: 10, 3: 10}
defaultRed = 150
defaultYellow = 2

signals = []
noOfSignals = 4
currentGreen = 0
nextGreen = (currentGreen + 1) % noOfSignals
currentYellow = 0

speeds = {"car": 2.25, "bus": 1.8, "truck": 1.8, "bike": 2.5}

x = {"right": [0, 0, 0], "down": [755, 727, 697],
     "left": [1400, 1400, 1400], "up": [602, 627, 657]}
y = {"right": [348, 370, 398], "down": [0, 0, 0],
     "left": [498, 466, 436], "up": [800, 800, 800]}

vehicles = {
    "right": {0: [], 1: [], 2: [], "crossed": 0},
    "down":  {0: [], 1: [], 2: [], "crossed": 0},
    "left":  {0: [], 1: [], 2: [], "crossed": 0},
    "up":    {0: [], 1: [], 2: [], "crossed": 0},
}
vehicleTypes     = {0: "car", 1: "bus", 2: "truck", 3: "bike"}
directionNumbers = {0: "right", 1: "down", 2: "left", 3: "up"}

signalCoods      = [(530, 230), (810, 230), (810, 570), (530, 570)]
signalTimerCoods = [(530, 210), (810, 210), (810, 550), (530, 550)]

stopLines    = {"right": 590, "down": 330, "left": 800, "up": 535}
defaultStop  = {"right": 580, "down": 320, "left": 810, "up": 545}

stoppingGap = 15
movingGap   = 15


simulation_start_time = time.time()   # starttid i sekunder

pygame.init()
simulation = pygame.sprite.Group()


def count_waiting_vehicles():
    counts = []
    for direction in ["right", "down", "left", "up"]:
        total = sum(
            1
            for lane in range(3)
            for v in vehicles[direction][lane]
            if v.crossed == 0
        )
        counts.append(total)
    return counts


def get_total_crossed():
    """Räknar ihop alla fordon som har passerat stopplinjen totalt."""
    return sum(vehicles[d]["crossed"] for d in ["right", "down", "left", "up"])


def get_elapsed_time():
    """Returnerar förfluten tid som en formaterad sträng: t.ex. '02:34'."""
    elapsed = int(time.time() - simulation_start_time)
    minutes = elapsed // 60
    seconds = elapsed % 60
    return f"{minutes:02d}:{seconds:02d}", elapsed



def get_green_time_for_direction(direction_index):
    if not USE_ML:
        return defaultGreen[direction_index]

    counts = count_waiting_vehicles()
    green_time = predict_green_time(ml_model, counts, currentGreen)


    print(
        f"[ML] Kö: R={counts[0]} D={counts[1]} L={counts[2]} U={counts[3]} "
        f"→ Signal {directionNumbers[direction_index]} får {green_time}s grön"
    )
    return green_time


class TrafficSignal:
    def __init__(self, red, yellow, green):
        self.red    = red
        self.yellow = yellow
        self.green  = green
        self.signalText = ""


class Vehicle(pygame.sprite.Sprite):
    def __init__(self, lane, vehicleClass, direction_number, direction):
        pygame.sprite.Sprite.__init__(self)
        self.lane             = lane
        self.vehicleClass     = vehicleClass
        self.speed            = speeds[vehicleClass]
        self.direction_number = direction_number
        self.direction        = direction
        self.x                = x[direction][lane]
        self.y                = y[direction][lane]
        self.crossed          = 0
        vehicles[direction][lane].append(self)
        self.index = len(vehicles[direction][lane]) - 1
        path = "images/" + direction + "/" + vehicleClass + ".png"
        self.image = pygame.image.load(path)

        prev = vehicles[direction][lane]
        if len(prev) > 1 and prev[self.index - 1].crossed == 0:
            if direction == "right":
                self.stop = prev[self.index-1].stop - prev[self.index-1].image.get_rect().width - stoppingGap
            elif direction == "left":
                self.stop = prev[self.index-1].stop + prev[self.index-1].image.get_rect().width + stoppingGap
            elif direction == "down":
                self.stop = prev[self.index-1].stop - prev[self.index-1].image.get_rect().height - stoppingGap
            elif direction == "up":
                self.stop = prev[self.index-1].stop + prev[self.index-1].image.get_rect().height + stoppingGap
        else:
            self.stop = defaultStop[direction]

        if direction == "right":
            x[direction][lane] -= self.image.get_rect().width + stoppingGap
        elif direction == "left":
            x[direction][lane] += self.image.get_rect().width + stoppingGap
        elif direction == "down":
            y[direction][lane] -= self.image.get_rect().height + stoppingGap
        elif direction == "up":
            y[direction][lane] += self.image.get_rect().height + stoppingGap

        simulation.add(self)

    def render(self, screen):
        screen.blit(self.image, (self.x, self.y))

    def move(self):
        if self.direction == "right":
            if self.crossed == 0 and self.x + self.image.get_rect().width > stopLines[self.direction]:
                self.crossed = 1
                vehicles[self.direction]["crossed"] += 1   # räkna passerade
            if (self.x + self.image.get_rect().width <= self.stop
                    or self.crossed == 1
                    or (currentGreen == 0 and currentYellow == 0)) \
               and (self.index == 0
                    or self.x + self.image.get_rect().width
                    < vehicles[self.direction][self.lane][self.index-1].x - movingGap):
                self.x += self.speed

        elif self.direction == "down":
            if self.crossed == 0 and self.y + self.image.get_rect().height > stopLines[self.direction]:
                self.crossed = 1
                vehicles[self.direction]["crossed"] += 1
            if (self.y + self.image.get_rect().height <= self.stop
                    or self.crossed == 1
                    or (currentGreen == 1 and currentYellow == 0)) \
               and (self.index == 0
                    or self.y + self.image.get_rect().height
                    < vehicles[self.direction][self.lane][self.index-1].y - movingGap):
                self.y += self.speed

        elif self.direction == "left":
            if self.crossed == 0 and self.x < stopLines[self.direction]:
                self.crossed = 1
                vehicles[self.direction]["crossed"] += 1
            if (self.x >= self.stop
                    or self.crossed == 1
                    or (currentGreen == 2 and currentYellow == 0)) \
               and (self.index == 0
                    or self.x > vehicles[self.direction][self.lane][self.index-1].x
                    + vehicles[self.direction][self.lane][self.index-1].image.get_rect().width
                    + movingGap):
                self.x -= self.speed

        elif self.direction == "up":
            if self.crossed == 0 and self.y < stopLines[self.direction]:
                self.crossed = 1
                vehicles[self.direction]["crossed"] += 1
            if (self.y >= self.stop
                    or self.crossed == 1
                    or (currentGreen == 3 and currentYellow == 0)) \
               and (self.index == 0
                    or self.y > vehicles[self.direction][self.lane][self.index-1].y
                    + vehicles[self.direction][self.lane][self.index-1].image.get_rect().height
                    + movingGap):
                self.y -= self.speed



def initialize():
    ts1 = TrafficSignal(0, defaultYellow, defaultGreen[0])
    signals.append(ts1)
    ts2 = TrafficSignal(ts1.red + ts1.yellow + ts1.green, defaultYellow, defaultGreen[1])
    signals.append(ts2)
    ts3 = TrafficSignal(defaultRed, defaultYellow, defaultGreen[2])
    signals.append(ts3)
    ts4 = TrafficSignal(defaultRed, defaultYellow, defaultGreen[3])
    signals.append(ts4)
    repeat()


def repeat():
    global currentGreen, currentYellow, nextGreen

    while signals[currentGreen].green > 0:
        updateValues()
        time.sleep(1)

    currentYellow = 1
    for i in range(3):
        for vehicle in vehicles[directionNumbers[currentGreen]][i]:
            vehicle.stop = defaultStop[directionNumbers[currentGreen]]

    while signals[currentGreen].yellow > 0:
        updateValues()
        time.sleep(1)

    currentYellow = 0

    signals[currentGreen].yellow = defaultYellow
    signals[currentGreen].red    = defaultRed

    currentGreen = nextGreen
    nextGreen = (currentGreen + 1) % noOfSignals

    signals[currentGreen].green = get_green_time_for_direction(currentGreen)
    signals[nextGreen].red = signals[currentGreen].yellow + signals[currentGreen].green
    repeat()


def updateValues():
    for i in range(noOfSignals):
        if i == currentGreen:
            if currentYellow == 0:
                signals[i].green  -= 1
            else:
                signals[i].yellow -= 1
        else:
            signals[i].red -= 1


def generateVehicles():
    while True:
        vehicle_type     = random.randint(0, 3)
        lane_number      = random.randint(1, 2)
        temp             = random.randint(0, 99)
        direction_number = 0
        dist = [25, 50, 75, 100]
        if   temp < dist[0]: direction_number = 0
        elif temp < dist[1]: direction_number = 1
        elif temp < dist[2]: direction_number = 2
        else:                direction_number = 3
        Vehicle(lane_number, vehicleTypes[vehicle_type],
                direction_number, directionNumbers[direction_number])
        time.sleep(1)



class Main:
    thread1 = threading.Thread(name="initialization", target=initialize)
    thread1.daemon = True
    thread1.start()

    black = (0, 0, 0)
    white = (255, 255, 255)
    gray  = (180, 180, 180)
    ml_color = (50, 200, 80) if USE_ML else (220, 60, 60)
    ml_label = "ML-styrning aktiv" if USE_ML else "Regelbaserad styrning"

    screenWidth  = 1400
    screenHeight = 800
    screenSize   = (screenWidth, screenHeight)

    background = pygame.image.load("images/intersection.png")
    screen = pygame.display.set_mode(screenSize)
    pygame.display.set_caption("Trafikljussimulering — ML-styrd")

    redSignal    = pygame.image.load("images/signals/red.png")
    yellowSignal = pygame.image.load("images/signals/yellow.png")
    greenSignal  = pygame.image.load("images/signals/green.png")
    font         = pygame.font.Font(None, 30)
    font_small   = pygame.font.Font(None, 22)

    thread2 = threading.Thread(name="generateVehicles", target=generateVehicles)
    thread2.daemon = True
    thread2.start()

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                sys.exit()

        screen.blit(background, (0, 0))

        for i in range(noOfSignals):
            if i == currentGreen:
                if currentYellow == 1:
                    signals[i].signalText = signals[i].yellow
                    screen.blit(yellowSignal, signalCoods[i])
                else:
                    signals[i].signalText = signals[i].green
                    screen.blit(greenSignal, signalCoods[i])
            else:
                signals[i].signalText = signals[i].red if signals[i].red <= 10 else "---"
                screen.blit(redSignal, signalCoods[i])

        signalTexts = ["", "", "", ""]
        for i in range(noOfSignals):
            signalTexts[i] = font.render(str(signals[i].signalText), True, white, black)
            screen.blit(signalTexts[i], signalTimerCoods[i])

        for vehicle in simulation:
            screen.blit(vehicle.image, [vehicle.x, vehicle.y])
            vehicle.move()

        panel_x = 10
        panel_w = 250

        # ML-status
        pygame.draw.rect(screen, (20, 20, 20), (panel_x, 10, panel_w, 26), border_radius=5)
        screen.blit(font_small.render(ml_label, True, ml_color), (panel_x + 8, 15))

        # Fordonsköer per riktning
        counts = count_waiting_vehicles()
        queue_str = f"Kö: H={counts[0]}  N={counts[1]}  V={counts[2]}  U={counts[3]}"
        pygame.draw.rect(screen, (20, 20, 20), (panel_x, 40, panel_w, 26), border_radius=5)
        screen.blit(font_small.render(queue_str, True, white), (panel_x + 8, 45))

        # Passerade fordon per riktning
        r = vehicles["right"]["crossed"]
        d = vehicles["down"]["crossed"]
        l = vehicles["left"]["crossed"]
        u = vehicles["up"]["crossed"]
        passed_dir = f"Passat: H={r}  N={d}  V={l}  U={u}"
        pygame.draw.rect(screen, (20, 20, 20), (panel_x, 70, panel_w, 26), border_radius=5)
        screen.blit(font_small.render(passed_dir, True, gray), (panel_x + 8, 75))

        # Totalt passerade fordon — stor och tydlig
        total = get_total_crossed()
        total_str = f"Totalt passerat: {total} fordon"
        pygame.draw.rect(screen, (30, 30, 30), (panel_x, 100, panel_w, 30), border_radius=5)
        screen.blit(font.render(total_str, True, (255, 220, 50)), (panel_x + 8, 105))

        # Förfluten tid
        time_str, elapsed_sec = get_elapsed_time()
        clock_label = f"Tid: {time_str}  ({elapsed_sec}s)"
        pygame.draw.rect(screen, (30, 30, 30), (panel_x, 134, panel_w, 30), border_radius=5)
        screen.blit(font.render(clock_label, True, (100, 200, 255)), (panel_x + 8, 139))

        # Fordon/minut (uppdateras löpande)
        if elapsed_sec >= 10:
            rate = round(total / elapsed_sec * 60, 1)
            rate_str = f"Flöde: {rate} fordon/min"
        else:
            rate_str = "Flöde: beräknar..."
        pygame.draw.rect(screen, (20, 20, 20), (panel_x, 168, panel_w, 26), border_radius=5)
        screen.blit(font_small.render(rate_str, True, (150, 255, 150)), (panel_x + 8, 173))
        # ─────────────────────────────────────────────────────────────────────

        pygame.display.update()


Main()