from robodk.robolink import Robolink

RDK = Robolink()

print("Connected!")

for item in RDK.ItemList():
    print(item.Name())